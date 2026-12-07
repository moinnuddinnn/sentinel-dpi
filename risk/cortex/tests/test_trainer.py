import numpy as np
import torch

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.simulator import simulate
from risk.cortex.data.splits import temporal_split
from risk.cortex.models.factory import create_model
from risk.cortex.training.trainer import (
    fit,
    make_loader,
    collect_predictions,
)

torch.set_num_threads(2)


def small_datasets():
    result = simulate()
    split = temporal_split(result)

    def select(indices):
        benign = [
            i for i in indices
            if not result.labels[i].malicious
        ][:4]

        malicious = [
            i for i in indices
            if result.labels[i].malicious
        ][:4]

        return DPIGraphDataset(
            result,
            sorted(benign + malicious),
            history_window=8,
        )

    return (
        select(split.train),
        select(split.validation),
    )


def test_prediction_collection():
    training, _ = small_datasets()

    model = create_model("mlp", hidden_dim=16)

    logits, labels = collect_predictions(
        model,
        make_loader(training),
    )

    assert logits.shape == labels.shape
    assert len(labels) == len(training)
    assert np.isfinite(logits).all()


def test_training_loop():
    training, validation = small_datasets()

    model = create_model("mlp", hidden_dim=16)

    result = fit(
        model,
        training,
        validation,
        training.binary_labels(),
        epochs=2,
        patience=2,
        verbose=False,
    )

    assert 1 <= result["best_epoch"] <= 2

    assert 0 <= result["best_validation_ap"] <= 1

    assert len(result["history"]) == 2

    assert not model.training


def test_hgt_training_loop():
    training, validation = small_datasets()

    model = create_model("hgt", hidden_dim=16)

    result = fit(
        model,
        training,
        validation,
        training.binary_labels(),
        epochs=1,
        verbose=False,
    )

    assert result["best_epoch"] == 1
