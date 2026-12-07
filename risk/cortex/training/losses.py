"""Class-aware neural risk training objectives."""

import torch
from torch import nn


def positive_class_weight(labels):
    labels = torch.as_tensor(
        labels, dtype=torch.float32
    )

    if labels.numel() == 0:
        raise ValueError("Empty training labels")

    if not torch.all(
        (labels == 0) | (labels == 1)
    ):
        raise ValueError("Labels must be binary")

    positives = labels.sum()
    negatives = labels.numel() - positives

    if positives.item() == 0:
        raise ValueError("Training set has no positive examples")

    if negatives.item() == 0:
        raise ValueError("Training set has no negative examples")

    return negatives / positives


def create_risk_loss(training_labels):
    weight = positive_class_weight(
        training_labels
    )

    return nn.BCEWithLogitsLoss(
        pos_weight=weight
    )
