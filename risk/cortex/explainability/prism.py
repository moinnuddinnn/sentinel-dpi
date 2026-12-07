"""Unified SENTINEL PRISM explanation interface."""

from risk.cortex.inference.multitask import assess_event

from risk.cortex.explainability.context import clone_memory
from risk.cortex.explainability.gradients import integrated_gradients
from risk.cortex.explainability.relations import explain_relations
from risk.cortex.explainability.entities import explain_entities
from risk.cortex.explainability.fidelity import evaluate_fidelity


def explain_event(
    model,
    checkpoint,
    frame,
    prior_memory,
    integration_steps=32,
    random_trials=8,
):
    prediction = assess_event(
        model,
        checkpoint,
        frame,
        clone_memory(prior_memory),
    )

    gradients = integrated_gradients(
        model,
        frame,
        prior_memory,
        steps=integration_steps,
    )

    relations = explain_relations(
        model,
        frame,
        prior_memory,
    )

    entities = explain_entities(
        model,
        frame,
        prior_memory,
    )

    fidelity = evaluate_fidelity(
        model,
        frame,
        prior_memory,
        random_trials=random_trials,
        explanation=relations,
    )

    return {
        "schema_version": 1,
        "engine": "SENTINEL PRISM",
        "event_id": frame.event_id,
        "timestamp_ms": frame.timestamp_ms,
        "prediction": prediction,
        "explanations": {
            "features": gradients,
            "relationships": relations,
            "entities": entities,
            "fidelity": fidelity,
        },
        "attribution_space": "uncalibrated_risk_logit",
        "advisory_only": True,
        "causal_claim": False,
    }
