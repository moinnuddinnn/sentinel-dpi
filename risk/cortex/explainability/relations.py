"""Paired relationship perturbation explanations."""

from risk.cortex.graph.schema import FORWARD_EDGE_TYPES

from risk.cortex.explainability.context import (
    clone_frame,
    score,
)


def mask_relations(frame, relation_types):
    modified = clone_frame(frame)

    for edge_type in relation_types:
        if edge_type not in FORWARD_EDGE_TYPES:
            raise ValueError("Unsupported forward relation")

        source, relation, destination = edge_type

        reverse = (
            destination,
            "rev_" + relation,
            source,
        )

        for key in (edge_type, reverse):
            edges = modified.graph[key].edge_index

            modified.graph[key].edge_index = (
                edges[:, :0].clone()
            )

    modified.graph.validate(
        raise_on_error=True
    )

    return modified


def explain_relations(model, frame, memory):
    original = score(
        model, frame, memory
    )

    explanations = []

    for edge_type in FORWARD_EDGE_TYPES:
        modified = mask_relations(
            frame, [edge_type]
        )

        perturbed = score(
            model, modified, memory
        )

        influence = original - perturbed

        explanations.append({
            "relation": list(edge_type),
            "forward_edges_removed": int(
                frame.graph[edge_type].edge_index.size(1)
            ),
            "perturbed_logit": perturbed,
            "signed_influence": influence,
            "absolute_influence": abs(influence),
        })

    explanations.sort(
        key=lambda row: row["absolute_influence"],
        reverse=True,
    )

    return {
        "method": "paired_relation_ablation",
        "original_logit": original,
        "relations": explanations,
    }
