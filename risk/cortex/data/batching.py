"""Batch independent heterogeneous graph examples."""

from dataclasses import dataclass

import torch
from torch_geometric.data import Batch


@dataclass
class GraphBatch:
    graph: Batch
    target_indices: torch.Tensor
    binary_labels: torch.Tensor
    threat_classes: torch.Tensor
    event_ids: tuple[str, ...]

    def to(self, device):
        return GraphBatch(
            graph=self.graph.to(device),
            target_indices=self.target_indices.to(device),
            binary_labels=self.binary_labels.to(device),
            threat_classes=self.threat_classes.to(device),
            event_ids=self.event_ids,
        )


def collate_graphs(examples):
    if not examples:
        raise ValueError("Cannot batch zero graphs")

    graphs = []
    indices = []

    offset = 0

    for example in examples:
        count = example.graph["request"].num_nodes

        if not 0 <= example.target_index < count:
            raise ValueError("Invalid graph target index")

        graphs.append(example.graph)

        indices.append(
            offset + example.target_index
        )

        offset += count

    return GraphBatch(
        graph=Batch.from_data_list(graphs),

        target_indices=torch.tensor(
            indices, dtype=torch.long
        ),

        binary_labels=torch.tensor(
            [e.binary_label for e in examples],
            dtype=torch.float32,
        ),

        threat_classes=torch.tensor(
            [e.threat_class for e in examples],
            dtype=torch.long,
        ),

        event_ids=tuple(
            e.event_id for e in examples
        ),
    )


def target_logits(model, batch):
    logits = model(batch.graph)

    return logits[batch.target_indices]
