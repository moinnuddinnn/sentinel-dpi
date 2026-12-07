import pytest
import torch

from risk.cortex.models.factory import (
    create_model,
    MODEL_NAMES,
)
from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.simulator import simulate
from risk.cortex.data.batching import (
    collate_graphs,
    target_logits,
)

torch.set_num_threads(2)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_training(name):
    dataset = DPIGraphDataset(
        simulate(), history_window=8
    )

    batch = collate_graphs([
        dataset[3],
        dataset[7],
    ])

    model = create_model(name, hidden_dim=16)

    logits = target_logits(model, batch)

    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        batch.binary_labels,
    )

    loss.backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)


def test_unknown_model():
    with pytest.raises(ValueError):
        create_model("unknown")
