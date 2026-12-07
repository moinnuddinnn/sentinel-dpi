"""Matched-size deletion experiments for graph explanations."""

from random import Random

from risk.cortex.graph.schema import FORWARD_EDGE_TYPES

from risk.cortex.explainability.context import score

from risk.cortex.explainability.relations import (
    explain_relations,
    mask_relations,
)


def evaluate_fidelity(
    model,
    frame,
    memory,
    top_k=3,
    random_trials=8,
    seed=42,
    explanation=None,
):
    relations = FORWARD_EDGE_TYPES

    if not 1 <= top_k < len(relations):
        raise ValueError("Invalid top-k value")

    if random_trials < 1:
        raise ValueError("Invalid random trial count")

    if explanation is None:
        explanation = explain_relations(
            model, frame, memory
        )

    original = score(model, frame, memory)

    selected = [
        tuple(row["relation"])
        for row in explanation["relations"][:top_k]
    ]

    def deletion_effect(group):
        modified = mask_relations(frame, group)

        perturbed = score(
            model, modified, memory
        )

        return abs(original - perturbed)

    selected_effect = deletion_effect(selected)

    rng = Random(seed)

    random_effects = [
        deletion_effect(
            rng.sample(relations, top_k)
        )
        for _ in range(random_trials)
    ]

    random_mean = (
        sum(random_effects) / random_trials
    )

    return {
        "method": "matched_relation_group_deletion",
        "top_k": top_k,
        "random_trials": random_trials,
        "top_k_deletion_effect": selected_effect,
        "random_mean_deletion_effect": random_mean,
        "fidelity_difference": (
            selected_effect - random_mean
        ),
        "random_effects": random_effects,
        "selected_relations": [
            list(relation) for relation in selected
        ],
    }
