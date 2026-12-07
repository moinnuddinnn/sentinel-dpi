"""Threat classification, relational surprise and uncertainty metrics."""

import numpy as np

from scipy.special import xlogy

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)


def predictive_entropy(probabilities):
    p = np.asarray(probabilities, dtype=float)

    if not np.isfinite(p).all():
        raise ValueError("Nonfinite probabilities")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability range")

    entropy = -(
        xlogy(p, p)
        + xlogy(1 - p, 1 - p)
    ) / np.log(2)

    return np.clip(entropy, 0, 1)


def evaluate_auxiliary(predictions):
    labels = predictions["threat_classes"]

    classes = predictions[
        "class_logits"
    ].argmax(axis=1)

    surprises = predictions["link_surprise"]
    correct = predictions["link_correct"]

    return {
        "threat_accuracy": float(
            accuracy_score(labels, classes)
        ),

        "threat_macro_f1": float(
            f1_score(
                labels,
                classes,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        ),

        "threat_confusion_matrix": confusion_matrix(
            labels,
            classes,
            labels=[0, 1, 2, 3],
        ).tolist(),

        "link_examples": int(len(surprises)),

        "link_coverage": float(
            len(surprises) / len(labels)
        ),

        "link_top1_accuracy": (
            float(correct.mean())
            if len(correct)
            else None
        ),

        "mean_relational_surprise": (
            float(surprises.mean())
            if len(surprises)
            else None
        ),
    }
