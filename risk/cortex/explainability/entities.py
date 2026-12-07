"""Entity feature and recurrent memory explanations."""

from risk.cortex.explainability.context import (
    clone_frame,
    clone_memory,
    score,
)


def explain_entities(model, frame, memory):
    original = score(
        model, frame, memory
    )

    results = []
    seen = set()

    for entity in frame.entities:
        if entity.key in seen:
            continue

        seen.add(entity.key)

        modified = clone_frame(frame)

        modified.graph[
            entity.node_type
        ].x[entity.node_index].zero_()

        feature_score = score(
            model, modified, memory
        )

        memory_influence = None

        if entity.key in memory:
            modified_memory = clone_memory(memory)

            del modified_memory[entity.key]

            memory_score = score(
                model,
                frame,
                modified_memory,
            )

            memory_influence = (
                original - memory_score
            )

        results.append({
            "node_type": entity.node_type,
            "node_index": entity.node_index,
            "feature_influence": (
                original - feature_score
            ),
            "memory_influence": memory_influence,
            "previously_observed": (
                entity.key in memory
            ),
        })

    results.sort(
        key=lambda row: abs(
            row["feature_influence"]
        ),
        reverse=True,
    )

    return {
        "method": "entity_feature_and_memory_ablation",
        "original_logit": original,
        "entities": results,
    }
