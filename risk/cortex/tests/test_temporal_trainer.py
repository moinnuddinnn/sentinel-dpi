import numpy as np
import torch

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.simulator import simulate
from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.temporal import prepare_stream
from risk.cortex.models.chronos import ChronosHGT
from risk.cortex.training.temporal_trainer import (
    fit_temporal,
    collect_temporal_predictions,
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

    return prepare_stream(
        DPIGraphDataset(
            result,
            history_window=4,
        )
    )


def test_temporal_prediction_collection():
    stream = small_stream(42)

    model = ChronosHGT(hidden_dim=8)

    logits, labels = collect_temporal_predictions(
        model, stream
    )

    assert logits.shape == (24,)
    assert labels.shape == (24,)
    assert np.isfinite(logits).all()


def test_temporal_training():
    training = small_stream(42)
    validation = small_stream(43)

    model = ChronosHGT(hidden_dim=8)

    before = model.memory_cell.weight_hh.detach().clone()

    result = fit_temporal(
        model,
        training,
        validation,
        epochs=1,
        chunk_size=4,
        verbose=False,
    )

    assert result["best_epoch"] == 1

    assert (
        0 <= result["best_validation_ap"] <= 1
    )

    after = model.memory_cell.weight_hh.detach()

    assert not torch.equal(before, after)


def test_warmup_outputs_excluded():
    dataset = DPIGraphDataset(
        simulate(),
        target_indices=range(10, 15),
        history_window=4,
    )

    stream = prepare_stream(dataset)

    model = ChronosHGT(hidden_dim=8)

    logits, labels = collect_temporal_predictions(
        model, stream
    )

    assert len(logits) == 5
    assert len(labels) == 5
    assert len(stream.frames) == 15
