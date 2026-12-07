import math

import pytest

from risk.cortex.explainability.fidelity import (
    evaluate_fidelity,
)

from risk.cortex.tests.test_prism_context import prism_fixture


def test_fidelity_output():
    model, stream = prism_fixture()

    result = evaluate_fidelity(
        model,
        stream.frames[0],
        {},
        top_k=2,
        random_trials=3,
    )

    assert len(result["selected_relations"]) == 2
    assert len(result["random_effects"]) == 3

    assert math.isfinite(
        result["fidelity_difference"]
    )


def test_fidelity_reproducibility():
    model, stream = prism_fixture()

    first = evaluate_fidelity(
        model, stream.frames[0], {},
        random_trials=2,
    )

    second = evaluate_fidelity(
        model, stream.frames[0], {},
        random_trials=2,
    )

    assert first == second


def test_invalid_top_k():
    model, stream = prism_fixture()

    with pytest.raises(ValueError):
        evaluate_fidelity(
            model, stream.frames[0], {},
            top_k=0,
        )
