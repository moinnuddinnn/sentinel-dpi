import pytest
import torch

from risk.cortex.training.losses import (
    positive_class_weight,
    create_risk_loss,
)


def test_positive_class_weight():
    labels = [0, 0, 0, 1]

    assert positive_class_weight(labels).item() == 3.0


def test_balanced_labels():
    assert positive_class_weight(
        [0, 0, 1, 1]
    ).item() == 1.0


def test_empty_labels_rejected():
    with pytest.raises(ValueError):
        positive_class_weight([])


def test_missing_class_rejected():
    for labels in ([0, 0], [1, 1]):
        with pytest.raises(ValueError):
            positive_class_weight(labels)


def test_nonbinary_labels_rejected():
    with pytest.raises(ValueError):
        positive_class_weight([0, 2, 1])


def test_loss_backward():
    criterion = create_risk_loss(
        [0, 0, 0, 1]
    )

    logits = torch.tensor(
        [0.5, -0.2, 0.1, -0.5],
        requires_grad=True,
    )

    labels = torch.tensor(
        [0.0, 0.0, 0.0, 1.0]
    )

    loss = criterion(logits, labels)

    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
