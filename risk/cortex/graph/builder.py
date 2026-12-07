"""Construct causal heterogeneous graph snapshots."""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch_geometric.data import HeteroData

from risk.cortex.graph.schema import (
    NODE_TYPES,
    EDGE_TYPES,
    FEATURE_DIMENSIONS,
)
from risk.cortex.graph.relations import extract_relations
from risk.cortex.graph.features import encode_features


@dataclass
class GraphSnapshot:
    graph: HeteroData
    node_indices: dict
    target_index: int
    cutoff_ms: int


def build_snapshot(events, target_event_id):
    indices = {
        node_type: {}
        for node_type in NODE_TYPES
    }

    histories = defaultdict(list)
    neighbors = defaultdict(set)
    relation_types = defaultdict(set)

    edges = {
        edge_type: set()
        for edge_type in EDGE_TYPES
    }

    seen_events = set()
    previous_time = -1
    target = None

    def register(node):
        node_type, entity_id = node
        mapping = indices[node_type]

        if entity_id not in mapping:
            mapping[entity_id] = len(mapping)

        return mapping[entity_id]

    for event in events:
        if event.timestamp_ms < previous_time:
            raise ValueError(
                "Events must be chronologically ordered"
            )

        if event.event_id in seen_events:
            raise ValueError("Duplicate event identifier")

        previous_time = event.timestamp_ms
        seen_events.add(event.event_id)

        observed_nodes = set()

        for source, relation, destination in extract_relations(event):
            source_type, _ = source
            destination_type, _ = destination

            source_index = register(source)
            destination_index = register(destination)

            edge_type = (
                source_type,
                relation,
                destination_type,
            )

            reverse_type = (
                destination_type,
                "rev_" + relation,
                source_type,
            )

            edges[edge_type].add(
                (source_index, destination_index)
            )

            edges[reverse_type].add(
                (destination_index, source_index)
            )

            neighbors[source].add(destination)
            neighbors[destination].add(source)

            relation_types[source].add(edge_type)
            relation_types[destination].add(reverse_type)

            observed_nodes.update((source, destination))

        for node in observed_nodes:
            histories[node].append(event)

        if event.event_id == target_event_id:
            target = event
            break

    if target is None:
        raise ValueError("Target event not found")

    graph = HeteroData()

    for node_type, mapping in indices.items():
        rows = []

        for entity_id in mapping:
            node = (node_type, entity_id)

            rows.append(
                encode_features(
                    histories[node],
                    target.timestamp_ms,
                    len(neighbors[node]),
                    len(relation_types[node]),
                )
            )

        graph[node_type].x = torch.tensor(
            rows,
            dtype=torch.float32,
        ).reshape(-1, FEATURE_DIMENSIONS[node_type])

    for edge_type, pairs in edges.items():
        if pairs:
            edge_index = torch.tensor(
                sorted(pairs),
                dtype=torch.long,
            ).t().contiguous()
        else:
            edge_index = torch.empty(
                (2, 0),
                dtype=torch.long,
            )

        graph[edge_type].edge_index = edge_index

    graph.validate(raise_on_error=True)

    return GraphSnapshot(
        graph=graph,
        node_indices=indices,
        target_index=indices["request"][target_event_id],
        cutoff_ms=target.timestamp_ms,
    )
