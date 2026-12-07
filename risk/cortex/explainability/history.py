"""Historical observation counterfactual replay."""

import torch

from risk.cortex.graph.builder import build_snapshot

from risk.cortex.data.temporal import (
    ENTITY_ROLES,
    EntityReference,
    TemporalFrame,
)

from risk.cortex.explainability.context import require_eval


def replay_frame(events, index, history_window):
    event = events[index]

    start = max(
        0, index - history_window + 1
    )

    snapshot = build_snapshot(
        events[start:index + 1],
        event.event_id,
    )

    entities = tuple(
        EntityReference(
            node_type=node_type,
            entity_id=getattr(event, field),
            node_index=snapshot.node_indices[
                node_type
            ][getattr(event, field)],
        )
        for node_type, field in ENTITY_ROLES
    )

    return TemporalFrame(
        graph=snapshot.graph,
        target_index=snapshot.target_index,
        timestamp_ms=event.timestamp_ms,
        event_id=event.event_id,
        entities=entities,
    )


@torch.no_grad()
def replay_logit(model, events, history_window=32):
    require_eval(model)

    if not events:
        raise ValueError("Empty observation history")

    if history_window < 1:
        raise ValueError("Invalid history window")

    if len({e.event_id for e in events}) != len(events):
        raise ValueError("Duplicate event identifiers")

    if any(
        a.timestamp_ms > b.timestamp_ms
        for a, b in zip(events, events[1:])
    ):
        raise ValueError("Nonchronological observations")

    memory = {}

    for index in range(len(events)):
        frame = replay_frame(
            events, index, history_window
        )

        logit = model.step(frame, memory)

        if not torch.isfinite(logit):
            raise ValueError("Nonfinite replay prediction")

    return float(logit.item())


def explain_history(
    model,
    events,
    history_window=32,
    max_candidates=3,
):
    events = tuple(events)

    if max_candidates < 1:
        raise ValueError("Invalid candidate count")

    original = replay_logit(
        model, events, history_window
    )

    start = max(
        0, len(events) - 1 - max_candidates
    )

    explanations = []

    for index in range(start, len(events) - 1):
        modified = (
            events[:index] + events[index + 1:]
        )

        perturbed = replay_logit(
            model, modified, history_window
        )

        explanations.append({
            "historical_position": index,
            "timestamp_ms": events[index].timestamp_ms,
            "signed_influence": original - perturbed,
            "absolute_influence": abs(original - perturbed),
        })

    explanations.sort(
        key=lambda row: row["absolute_influence"],
        reverse=True,
    )

    return {
        "method": "historical_observation_deletion_replay",
        "original_logit": original,
        "target_event_id": events[-1].event_id,
        "history_length": len(events),
        "evaluated_candidates": len(explanations),
        "observations": explanations,
    }
