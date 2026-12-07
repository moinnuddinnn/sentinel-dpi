import numpy as np
import pytest

from risk.cortex.evaluation.metrics import evaluate_predictions
from risk.cortex.evaluation.calibration import (
    fit_calibration,
    calibrate,
    review_threshold,
)


def test_perfect_ranking():
    result = evaluate_predictions(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        0.5,
    )

    assert result["average_precision"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["recall"] == 1.0


def test_invalid_probabilities():
    with pytest.raises(ValueError):
        evaluate_predictions(
            [0, 1], [0.1, 1.5], 0.5
        )


def test_calibrated_probabilities():
    logits = [-2, -1, 0, 1, 2, 3]
    labels = [0, 0, 1, 0, 1, 1]

    calibration = fit_calibration(logits, labels)

    probabilities = calibrate(logits, calibration)

    assert calibration["scale"] > 0
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.all(np.diff(probabilities) > 0)


def test_review_budget():
    probabilities = np.linspace(0, 1, 100)

    threshold = review_threshold(
        probabilities, 0.15
    )

    assert np.sum(probabilities > threshold) == 15


def test_review_budget_with_ties():
    probabilities = np.full(100, 0.5)

    threshold = review_threshold(
        probabilities, 0.15
    )

    assert np.sum(probabilities > threshold) <= 15


def test_single_class_rejected():
    with pytest.raises(ValueError):
        fit_calibration([0.1, 0.2], [0, 0])
