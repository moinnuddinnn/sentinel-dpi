from dataclasses import replace

import torch

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.labels import ThreatLabel, ThreatType
from risk.cortex.data.simulator import SimulationResult, simulate
from risk.cortex.data.temporal import prepare_stream
from risk.cortex.models.multitask import MultiTaskChronos


torch.set_num_threads(2)


def example_stream():
    first = simulate().events[0]

    second = replace(
        first,
        event_id="test-request-2",
        session_id="test-session-2",
        device_id="second-test-device",
        timestamp_ms=first.timestamp_ms + 1000,
    )

    third = replace(
        first,
        event_id="test-request-3",
        session_id="test-session-3",
        timestamp_ms=first.timestamp_ms + 2000,
    )

    events = (first, second, third)

    result = SimulationResult(
        events=events,
        labels=tuple(
            ThreatLabel(
                event.event_id,
                ThreatType.BENIGN,
            )
            for event in events
        ),
    )

    return prepare_stream(
        DPIGraphDataset(result)
    )


def test_output_dimensions():
    model = MultiTaskChronos(hidden_dim=8)

    frame = example_stream().frames[0]

    output = model.step_multitask(frame, {})

    assert output.risk_logit.ndim == 0
    assert output.threat_logits.shape == (4,)


def test_threat_probability_distribution():
    model = MultiTaskChronos(hidden_dim=8)

    output = model.step_multitask(
        example_stream().frames[0], {}
    )

    probabilities = torch.softmax(
        output.threat_logits, dim=0
    )

    torch.testing.assert_close(
        probabilities.sum(),
        torch.tensor(1.0),
    )


def test_link_requires_history():
    model = MultiTaskChronos(hidden_dim=8)

    output = model.step_multitask(
        example_stream().frames[0], {}
    )

    assert output.link_logits is None
    assert output.link_target is None


def test_link_prediction():
    model = MultiTaskChronos(hidden_dim=8)
    memory = {}

    frames = example_stream().frames

    model.step_multitask(frames[0], memory)
    model.step_multitask(frames[1], memory)

    output = model.step_multitask(frames[2], memory)

    assert output.link_logits.shape == (2,)
    assert output.link_target in (0, 1)
    assert torch.isfinite(output.link_logits).all()


def test_link_uses_prior_memory():
    model = MultiTaskChronos(hidden_dim=8)
    model.eval()

    frames = example_stream().frames
    memory = {}

    with torch.no_grad():
        model.step_multitask(frames[0], memory)
        model.step_multitask(frames[1], memory)

        expected, target = model.predict_link(
            frames[2], memory
        )

        output = model.step_multitask(
            frames[2], memory
        )

    torch.testing.assert_close(
        expected, output.link_logits
    )

    assert target == output.link_target


def test_multiple_heads_receive_gradients():
    model = MultiTaskChronos(hidden_dim=8)
    memory = {}

    for frame in example_stream().frames:
        output = model.step_multitask(frame, memory)

    loss = (
        output.risk_logit.square()
        + output.threat_logits.square().mean()
        + torch.nn.functional.cross_entropy(
            output.link_logits.unsqueeze(0),
            torch.tensor([output.link_target]),
        )
    )

    loss.backward()

    assert model.threat_head[-1].weight.grad is not None
    assert model.device_projection.weight.grad is not None
    assert model.citizen_projection.weight.grad is not None
    assert model.memory_cell.weight_hh.grad is not None
