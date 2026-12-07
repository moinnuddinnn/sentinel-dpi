import numpy as np
import torch

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.simulator import simulate
from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.multitask import prepare_multitask_stream
from risk.cortex.models.multitask import MultiTaskChronos

from risk.cortex.training.multitask_trainer import (
    fit_multitask,
    collect_predictions,
)


torch.set_num_threads(2)


def small_stream(seed):
    result = simulate(
        SimulationConfig(
            seed=seed,
            event_count=24,
            attack_campaigns=3,
        )
    )

    return prepare_multitask_stream(
        DPIGraphDataset(
            result,
            history_window=4,
        )
    )


def test_prediction_shapes():
    model = MultiTaskChronos(hidden_dim=8)

    predictions = collect_predictions(
        model, small_stream(42)
    )

    assert predictions["risk_logits"].shape == (24,)
    assert predictions["class_logits"].shape == (24, 4)
    assert predictions["threat_classes"].shape == (24,)
    assert np.isfinite(predictions["risk_logits"]).all()


def test_multitask_training():
    model = MultiTaskChronos(hidden_dim=8)

    before = model.threat_head[-1].weight.detach().clone()

    result = fit_multitask(
        model,
        small_stream(42),
        small_stream(43),
        epochs=1,
        chunk_size=4,
        verbose=False,
    )

    assert result["best_epoch"] == 1

    assert not torch.equal(
        before,
        model.threat_head[-1].weight.detach(),
    )


def test_evaluation_is_deterministic():
    model = MultiTaskChronos(hidden_dim=8)
    stream = small_stream(42)

    first = collect_predictions(model, stream)
    second = collect_predictions(model, stream)

    np.testing.assert_allclose(
        first["risk_logits"],
        second["risk_logits"],
    )


def test_warmup_labels_excluded():
    stream = prepare_multitask_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(10, 15),
            history_window=4,
        )
    )

    predictions = collect_predictions(
        MultiTaskChronos(hidden_dim=8),
        stream,
    )

    assert len(predictions["risk_logits"]) == 5
    assert len(predictions["threat_classes"]) == 5
