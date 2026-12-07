"""Evaluation metrics for imbalanced cybersecurity datasets."""

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
)


def evaluate_predictions(labels, probabilities, threshold):
    labels = np.asarray(labels)
    probabilities = np.asarray(
        probabilities, dtype=float
    )

    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Expected one-dimensional inputs")

    if labels.shape != probabilities.shape:
        raise ValueError("Prediction-label mismatch")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both binary classes are required")

    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite probabilities")

    if np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Invalid probability range")

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")

    predictions = (
        probabilities > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),

        "roc_auc": float(
            roc_auc_score(labels, probabilities)
        ),

        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),

        "recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),

        "f1": float(
            f1_score(labels, predictions, zero_division=0)
        ),

        "brier_score": float(
            brier_score_loss(labels, probabilities)
        ),

        "false_positive_rate": float(
            fp / (fp + tn)
        ),

        "review_rate": float(predictions.mean()),

        "positive_prevalence": float(labels.mean()),

        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }
