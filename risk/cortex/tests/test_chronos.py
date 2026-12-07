from dataclasses import replace

import torch

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.labels import ThreatLabel, ThreatType
from risk.cortex.data.simulator import SimulationResult, simulate
from risk.cortex.data.temporal import prepare_stream
from risk.cortex.models.chronos import (
    ChronosHGT,
    detach_memory,
)

torch.set_num_threads(2)


def repeated_stream():
    first = simulate().events[0]

    second = replace(
        first,
        event_id="repeated-request",
        session_id="repeated-session",
        timestamp_ms=first.timestamp_ms + 1000,
    )

    result = SimulationResult(
        events=(first, second),
        labels=(
            ThreatLabel(first.event_id, ThreatType.BENIGN),
            ThreatLabel(second.event_id, ThreatType.BENIGN),
        ),
    )

    return prepare_stream(
        DPIGraphDataset(result)
    )


def test_temporal_forward():
    stream = repeated_stream()

    model = ChronosHGT(hidden_dim=16)
    memory = {}

    logit = model.step(stream.frames[0], memory)

    assert logit.ndim == 0
    assert torch.isfinite(logit)
    assert len(memory) > 0


def test_memory_persists():
    stream = repeated_stream()

    model = ChronosHGT(hidden_dim=16)
    model.eval()

    memory = {}

    with torch.no_grad():
        model.step(stream.frames[0], memory)

        key = stream.frames[0].entities[0].key

        previous = memory[key][0].clone()

        model.step(stream.frames[1], memory)

        current, timestamp = memory[key]

    assert not torch.allclose(previous, current)

    assert timestamp == stream.frames[1].timestamp_ms


def test_memory_reset_ablation():
    stream = repeated_stream()

    model = ChronosHGT(hidden_dim=16)
    model.eval()

    memory = {}

    with torch.no_grad():
        first = model.step(
            stream.frames[1],
            memory,
            use_memory=False,
        )

        second = model.step(
            stream.frames[1],
            {},
            use_memory=False,
        )

    assert not memory
    torch.testing.assert_close(first, second)


def test_gradient_flows_through_time():
    stream = repeated_stream()

    model = ChronosHGT(hidden_dim=16)
    memory = {}

    model.step(stream.frames[0], memory)

    key = stream.frames[0].entities[0].key
    previous_hidden = memory[key][0]

    second = model.step(
        stream.frames[1], memory
    )

    gradient = torch.autograd.grad(
        second,
        previous_hidden,
    )[0]

    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient).item() > 0


def test_memory_detachment():
    stream = repeated_stream()

    model = ChronosHGT(hidden_dim=16)
    memory = {}

    model.step(stream.frames[0], memory)

    detach_memory(memory)

    assert all(
        hidden.grad_fn is None
        and not hidden.requires_grad
        for hidden, _ in memory.values()
    )
