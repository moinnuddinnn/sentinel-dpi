import torch

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.simulator import simulate
from risk.cortex.data.temporal import prepare_stream
from risk.cortex.models.multitask import MultiTaskChronos

from risk.cortex.inference.multitask import (
    load_multitask_checkpoint,
    assess_event,
)


def checkpoint(model):
    return {
        "model_name": "multitask_chronos",
        "hidden_dim": 8,
        "history_window": 4,
        "state_dict": model.state_dict(),
        "class_weight": 0.5,
        "link_weight": 0.2,
        "calibration": {
            "scale": 1.0,
            "bias": 0.0,
        },
        "review_threshold": 0.5,
        "uncertainty_threshold": 0.8,
    }


def test_checkpoint_roundtrip(tmp_path):
    model = MultiTaskChronos(hidden_dim=8)

    path = tmp_path / "model.pt"

    torch.save(checkpoint(model), path)

    restored, metadata = load_multitask_checkpoint(path)

    assert not restored.training

    for key, value in model.state_dict().items():
        torch.testing.assert_close(
            value,
            restored.state_dict()[key],
        )


def test_structured_prediction():
    model = MultiTaskChronos(hidden_dim=8)
    model.eval()

    stream = prepare_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(3),
        )
    )

    result = assess_event(
        model,
        checkpoint(model),
        stream.frames[0],
        {},
    )

    assert 0 <= result["risk_probability"] <= 1
    assert 0 <= result["predictive_uncertainty"] <= 1
    assert result["advisory_only"]
    assert len(result["threat_distribution"]) == 4
    assert result["relational_surprise"] is None


def test_untrained_heads_suppressed():
    model = MultiTaskChronos(hidden_dim=8)
    model.eval()

    metadata = checkpoint(model)
    metadata["class_weight"] = 0
    metadata["link_weight"] = 0

    stream = prepare_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(1),
        )
    )

    result = assess_event(
        model, metadata, stream.frames[0], {}
    )

    assert result["predicted_threat"] is None
    assert result["threat_distribution"] is None
    assert result["relational_surprise"] is None
