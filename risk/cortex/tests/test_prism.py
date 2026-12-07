import json

import pytest

from risk.cortex.explainability.prism import explain_event

from risk.cortex.tests.test_prism_context import prism_fixture
from risk.cortex.tests.test_multitask_inference import checkpoint


def test_complete_explanation():
    model, stream = prism_fixture()

    result = explain_event(
        model,
        checkpoint(model),
        stream.frames[0],
        {},
        integration_steps=4,
        random_trials=2,
    )

    assert result["engine"] == "SENTINEL PRISM"
    assert result["advisory_only"]
    assert not result["causal_claim"]

    assert set(result["explanations"]) == {
        "features",
        "relationships",
        "entities",
        "fidelity",
    }


def test_explanation_serializable():
    model, stream = prism_fixture()

    result = explain_event(
        model,
        checkpoint(model),
        stream.frames[0],
        {},
        integration_steps=4,
        random_trials=2,
    )

    serialized = json.dumps(
        result, allow_nan=False
    )

    assert json.loads(serialized) == result


def test_prior_memory_unchanged():
    model, stream = prism_fixture()

    memory = {}

    explain_event(
        model,
        checkpoint(model),
        stream.frames[0],
        memory,
        integration_steps=4,
        random_trials=2,
    )

    assert memory == {}


def test_consistent_explanation_scores():
    model, stream = prism_fixture()

    result = explain_event(
        model,
        checkpoint(model),
        stream.frames[0],
        {},
        integration_steps=4,
        random_trials=2,
    )

    explanations = result["explanations"]

    reference = explanations["features"]["original_logit"]

    assert explanations["relationships"]["original_logit"] == pytest.approx(reference)
    assert explanations["entities"]["original_logit"] == pytest.approx(reference)
