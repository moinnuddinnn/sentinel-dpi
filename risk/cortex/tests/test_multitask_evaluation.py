import numpy as np
import pytest

from risk.cortex.evaluation.multitask import (
    predictive_entropy,
    evaluate_auxiliary,
)


def test_maximum_uncertainty():
    assert predictive_entropy(0.5) == pytest.approx(1)


def test_entropy_boundaries():
    np.testing.assert_allclose(
        predictive_entropy([0, 1]),
        [0, 0],
    )


def test_entropy_symmetry():
    assert predictive_entropy(0.1) == pytest.approx(
        predictive_entropy(0.9)
    )


def test_invalid_probability():
    with pytest.raises(ValueError):
        predictive_entropy(1.5)


def test_perfect_threat_classification():
    result = evaluate_auxiliary({
        "threat_classes": np.array([0, 1, 2, 3]),
        "class_logits": np.eye(4),
        "link_surprise": np.array([0.1, 0.2]),
        "link_correct": np.array([1, 1]),
    })

    assert result["threat_macro_f1"] == 1.0
    assert result["link_top1_accuracy"] == 1.0
    assert result["link_coverage"] == 0.5


def test_missing_link_history():
    result = evaluate_auxiliary({
        "threat_classes": np.array([0]),
        "class_logits": np.array([[1, 0, 0, 0]]),
        "link_surprise": np.array([]),
        "link_correct": np.array([]),
    })

    assert result["link_examples"] == 0
    assert result["link_top1_accuracy"] is None
