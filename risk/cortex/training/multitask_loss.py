"""Composite learning objectives for temporal graph intelligence."""

import math

import torch
import torch.nn.functional as F


def multitask_loss(
    outputs,
    binary_labels,
    threat_classes,
    risk_criterion,
    class_weight=0.5,
    link_weight=0.2,
):
    if not outputs:
        raise ValueError("Empty neural outputs")

    if not (
        len(outputs)
        == len(binary_labels)
        == len(threat_classes)
    ):
        raise ValueError("Supervision count mismatch")

    if any(
        not math.isfinite(weight) or weight < 0
        for weight in (class_weight, link_weight)
    ):
        raise ValueError("Invalid objective weight")

    risk_logits = torch.stack([
        output.risk_logit
        for output in outputs
    ])

    class_logits = torch.stack([
        output.threat_logits
        for output in outputs
    ])

    risk_targets = risk_logits.new_tensor(
        binary_labels
    )

    class_targets = torch.as_tensor(
        threat_classes,
        dtype=torch.long,
        device=class_logits.device,
    )

    risk = risk_criterion(
        risk_logits, risk_targets
    )

    classification = F.cross_entropy(
        class_logits, class_targets
    )

    link_losses = []

    for output in outputs:
        if output.link_logits is None:
            continue

        target = torch.tensor(
            [output.link_target],
            device=output.link_logits.device,
        )

        link_losses.append(
            F.cross_entropy(
                output.link_logits.unsqueeze(0),
                target,
            )
        )

    link = (
        torch.stack(link_losses).mean()
        if link_losses
        else risk.new_zeros(())
    )

    total = (
        risk
        + class_weight * classification
        + link_weight * link
    )

    return total, {
        "risk": risk.detach().item(),
        "classification": classification.detach().item(),
        "link": link.detach().item(),
        "link_examples": len(link_losses),
    }
