import torch
import pytest

from risk.cortex.graph.builder import build_snapshot
from risk.cortex.models.hgt import SentinelHGT
from risk.cortex.inference.snapshot import predict_snapshot
from risk.cortex.tests.test_events import event
from risk.cortex.tests.test_builder import second_event

torch.set_num_threads(2)


def test_event_driven_inference():
    snapshot = build_snapshot(
        [event(), second_event()],
        "request-002",
    )

    model = SentinelHGT()
    model.eval()

    probability = predict_snapshot(model, snapshot)

    assert 0.0 <= probability <= 1.0


def test_snapshot_determinism():
    snapshot = build_snapshot([event()], "request-001")

    model = SentinelHGT()
    model.eval()

    first = predict_snapshot(model, snapshot)
    second = predict_snapshot(model, snapshot)

    assert first == second


def test_training_mode_rejected():
    snapshot = build_snapshot([event()], "request-001")

    model = SentinelHGT()
    model.train()

    with pytest.raises(ValueError):
        predict_snapshot(model, snapshot)


def test_event_driven_backpropagation():
    snapshot = build_snapshot(
        [event(), second_event()],
        "request-002",
    )

    model = SentinelHGT()

    logits = model(snapshot.graph)

    target = logits[snapshot.target_index]

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        target,
        torch.tensor(1.0),
    )

    loss.backward()

    assert torch.isfinite(loss)

    gradient = model.risk_head[-1].weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
