"""Chronological graph streams for recurrent entity memory."""

from dataclasses import dataclass

from torch_geometric.data import HeteroData

from risk.cortex.graph.builder import build_snapshot


ENTITY_ROLES = (
    ("citizen", "citizen_id"),
    ("device", "device_id"),
    ("institution", "institution_id"),
    ("institution", "issuer_id"),
    ("credential", "credential_id"),
    ("consent", "consent_id"),
    ("resource", "resource_id"),
)


@dataclass(frozen=True, slots=True)
class EntityReference:
    node_type: str
    entity_id: str
    node_index: int

    @property
    def key(self):
        return self.node_type, self.entity_id


@dataclass
class TemporalFrame:
    graph: HeteroData
    target_index: int
    timestamp_ms: int
    event_id: str
    entities: tuple[EntityReference, ...]


@dataclass
class TemporalStream:
    frames: tuple[TemporalFrame, ...]
    targets: tuple[int, ...]
    labels: tuple[int, ...]


def prepare_stream(dataset):
    targets = dataset.indices

    expected = tuple(
        range(targets[0], targets[-1] + 1)
    )

    if targets != expected:
        raise ValueError(
            "Temporal targets must be contiguous and ordered"
        )

    result = dataset.result
    frames = []

    for index in range(targets[-1] + 1):
        event = result.events[index]

        start = max(
            0,
            index - dataset.history_window + 1,
        )

        snapshot = build_snapshot(
            result.events[start:index + 1],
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

        frames.append(
            TemporalFrame(
                graph=snapshot.graph,
                target_index=snapshot.target_index,
                timestamp_ms=event.timestamp_ms,
                event_id=event.event_id,
                entities=entities,
            )
        )

    return TemporalStream(
        frames=tuple(frames),
        targets=targets,
        labels=tuple(
            result.labels[i].binary_label
            for i in targets
        ),
    )
