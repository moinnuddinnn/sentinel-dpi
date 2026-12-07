"""Validation-only calibration and review budget selection."""

import numpy as np

from scipy.special import expit
from scipy.optimize import minimize


def fit_calibration(logits, labels):
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=float)

    if logits.ndim != 1 or labels.shape != logits.shape:
        raise ValueError("Invalid calibration inputs")

    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite calibration logits")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both binary classes required")

    def objective(params):
        scale, bias = params

        z = scale * logits + bias

        loss = np.mean(
            np.logaddexp(0, z) - labels * z
        )

        regularization = 1e-4 * (
            (scale - 1) ** 2 + bias ** 2
        )

        return loss + regularization

    result = minimize(
        objective,
        x0=[1.0, 0.0],
        bounds=[
            (0.05, 20.0),
            (-20.0, 20.0),
        ],
        method="L-BFGS-B",
    )

    if not result.success:
        raise RuntimeError(
            f"Calibration failed: {result.message}"
        )

    return {
        "scale": float(result.x[0]),
        "bias": float(result.x[1]),
    }


def calibrate(logits, calibration):
    logits = np.asarray(logits, dtype=float)

    return expit(
        calibration["scale"] * logits
        + calibration["bias"]
    )


def review_threshold(
    validation_probabilities,
    review_budget=0.15,
):
    probabilities = np.asarray(
        validation_probabilities,
        dtype=float,
    )

    if probabilities.ndim != 1 or not probabilities.size:
        raise ValueError("Empty or invalid validation probabilities")

    if not 0 < review_budget < 1:
        raise ValueError("Invalid review budget")

    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite probabilities")

    if np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Invalid probability range")

    allowed = int(
        np.floor(len(probabilities) * review_budget)
    )

    descending = np.sort(probabilities)[::-1]

    return float(descending[allowed])
