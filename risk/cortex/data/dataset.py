"""On-demand causal graph datasets for CORTEX."""

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from torch_geometric.data import HeteroData

from risk.cortex.data.labels import ThreatType
from risk.cortex.data.loader import validate_dataset
from risk.cortex.graph.builder import build_snapshot


THREAT_CLASSES = {
    ThreatType.BENIGN: 0,
    ThreatType.COORDINATED_FRAUD: 1,
    ThreatType.CREDENTIAL_MISUSE: 2,
    ThreatType.INSTITUTIONAL_COLLUSION: 3,
}


@dataclass
class GraphExample:
    graph: HeteroData
    target_index: int
    binary_label: int
    threat_class: int
    event_id: str


class DPIGraphDataset(Dataset):

    def __init__(
        self,
        result,
        target_indices=None,
        history_window=64,
    ):
        validate_dataset(result)

        if type(history_window) is not int or history_window < 1:
            raise ValueError("Invalid history window")

        self.result = result
        self.history_window = history_window

        if target_indices is None:
            target_indices = range(len(result.events))

        self.indices = tuple(target_indices)

        if not self.indices:
            raise ValueError("Empty target partition")

        if len(set(self.indices)) != len(self.indices):
            raise ValueError("Duplicate target indices")

        if any(
            type(index) is not int
            or not 0 <= index < len(result.events)
            for index in self.indices
        ):
            raise ValueError("Invalid target index")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]

        start = max(
            0,
            index - self.history_window + 1,
        )

        events = self.result.events[start:index + 1]
        event = self.result.events[index]
        label = self.result.labels[index]

        snapshot = build_snapshot(
            events,
            event.event_id,
        )

        return GraphExample(
            graph=snapshot.graph,
            target_index=snapshot.target_index,
            binary_label=label.binary_label,
            threat_class=THREAT_CLASSES[label.threat_type],
            event_id=event.event_id,
        )

    def binary_labels(self):
        return torch.tensor(
            [
                self.result.labels[i].binary_label
                for i in self.indices
            ],
            dtype=torch.float32,
        )
