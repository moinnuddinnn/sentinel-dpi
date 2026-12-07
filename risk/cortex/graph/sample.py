"""Small synthetic graph for neural-engine smoke tests."""

import torch
from torch_geometric.data import HeteroData

from risk.cortex.graph.schema import (
    NODE_TYPES,
    FEATURE_DIMENSIONS,
    FORWARD_EDGE_TYPES,
)


def create_sample_graph(seed=42):
    generator = torch.Generator().manual_seed(seed)

    graph = HeteroData()

    counts = {
        "citizen": 12,
        "device": 8,
        "institution": 4,
        "credential": 12,
        "session": 20,
        "consent": 16,
        "request": 24,
        "resource": 6,
    }

    for node_type in NODE_TYPES:
        graph[node_type].x = torch.rand(
            counts[node_type],
            FEATURE_DIMENSIONS[node_type],
            generator=generator,
        )

    for source, relation, destination in FORWARD_EDGE_TYPES:
        source_count = counts[source]
        destination_count = counts[destination]

        source_index = torch.randint(
            source_count,
            (32,),
            generator=generator,
        )

        destination_index = torch.randint(
            destination_count,
            (32,),
            generator=generator,
        )

        edges = torch.stack(
            [source_index, destination_index],
            dim=0,
        )

        graph[source, relation, destination].edge_index = edges

        graph[
            destination,
            "rev_" + relation,
            source,
        ].edge_index = edges.flip(0)

    graph["request"].y = torch.randint(
        0,
        2,
        (counts["request"],),
        generator=generator,
    ).float()

    graph.validate(raise_on_error=True)

    return graph
