"""Shared graph representations for comparative experiments."""

import torch
import torch.nn.functional as F

from risk.cortex.graph.schema import NODE_TYPES, EDGE_TYPES


def homogeneous_graph(graph):
    offsets = {}
    features = []

    offset = 0

    for type_id, node_type in enumerate(NODE_TYPES):
        x = graph[node_type].x
        count = x.size(0)

        offsets[node_type] = offset

        type_vector = F.one_hot(
            torch.full(
                (count,),
                type_id,
                dtype=torch.long,
                device=x.device,
            ),
            num_classes=len(NODE_TYPES),
        ).to(x.dtype)

        features.append(
            torch.cat((x, type_vector), dim=1)
        )

        offset += count

    x = torch.cat(features, dim=0)

    all_edges = []
    all_types = []

    for relation_id, edge_type in enumerate(EDGE_TYPES):
        source, _, destination = edge_type

        edges = graph[edge_type].edge_index

        shift = edges.new_tensor([
            [offsets[source]],
            [offsets[destination]],
        ])

        all_edges.append(edges + shift)

        all_types.append(
            torch.full(
                (edges.size(1),),
                relation_id,
                dtype=torch.long,
                device=edges.device,
            )
        )

    edge_index = torch.cat(all_edges, dim=1)
    relation_ids = torch.cat(all_types)

    start = offsets["request"]
    end = start + graph["request"].num_nodes

    return x, edge_index, relation_ids, slice(start, end)


def mean_neighbors(x, edge_index):
    source, destination = edge_index

    result = torch.zeros_like(x)

    result.index_add_(
        0, destination, x[source]
    )

    degree = x.new_zeros(x.size(0))

    degree.index_add_(
        0,
        destination,
        x.new_ones(destination.numel()),
    )

    return result / degree.clamp_min(1).unsqueeze(1)


def neighborhood_features(graph):
    x, edges, _, request_slice = homogeneous_graph(graph)

    first_hop = mean_neighbors(x, edges)
    second_hop = mean_neighbors(first_hop, edges)

    combined = torch.cat(
        (x, first_hop, second_hop),
        dim=1,
    )

    return combined[request_slice]
