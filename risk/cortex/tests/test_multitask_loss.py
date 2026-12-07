import pytest
import torch

from risk.cortex.models.multitask import MultiTaskOutput
from risk.cortex.training.multitask_loss import multitask_loss


def outputs():
    return [
        MultiTaskOutput(
            risk_logit=torch.tensor(
                0.2, requires_grad=True
            ),
            threat_logits=torch.tensor(
                [0.1, 0.2, 0.3, 0.4],
                requires_grad=True,
            ),
            link_logits=torch.tensor(
                [0.2, 0.8], requires_grad=True
            ),
            link_target=1,
        ),
        MultiTaskOutput(
            risk_logit=torch.tensor(
                -0.5, requires_grad=True
            ),
            threat_logits=torch.tensor(
                [0.4, 0.3, 0.2, 0.1],
                requires_grad=True,
            ),
            link_logits=None,
            link_target=None,
        ),
    ]


def test_composite_loss():
    values = outputs()

    loss, details = multitask_loss(
        values,
        [1, 0],
        [2, 0],
        torch.nn.BCEWithLogitsLoss(),
    )

    assert torch.isfinite(loss)
    assert details["link_examples"] == 1


def test_composite_gradient():
    values = outputs()

    loss, _ = multitask_loss(
        values,
        [1, 0],
        [2, 0],
        torch.nn.BCEWithLogitsLoss(),
    )

    loss.backward()

    assert values[0].risk_logit.grad is not None
    assert values[0].threat_logits.grad is not None
    assert values[0].link_logits.grad is not None


def test_binary_only_ablation():
    loss, details = multitask_loss(
        outputs(),
        [1, 0],
        [2, 0],
        torch.nn.BCEWithLogitsLoss(),
        class_weight=0,
        link_weight=0,
    )

    assert loss.item() == pytest.approx(
        details["risk"]
    )


def test_no_link_history():
    values = outputs()[1:]

    loss, details = multitask_loss(
        values,
        [0],
        [0],
        torch.nn.BCEWithLogitsLoss(),
    )

    assert torch.isfinite(loss)
    assert details["link"] == 0
    assert details["link_examples"] == 0


def test_invalid_objective_weight():
    with pytest.raises(ValueError):
        multitask_loss(
            outputs(),
            [1, 0],
            [2, 0],
            torch.nn.BCEWithLogitsLoss(),
            class_weight=-1,
        )
