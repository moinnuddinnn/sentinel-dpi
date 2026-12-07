from dataclasses import replace

import pytest
import torch

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.simulator import simulate
from risk.cortex.data.splits import temporal_split


def test_dataset_length():
    result = simulate()
    split = temporal_split(result)

    dataset = DPIGraphDataset(
        result, split.train
    )

    assert len(dataset) == len(split.train)


def test_history_window():
    dataset = DPIGraphDataset(
        simulate(), history_window=16
    )

    sample = dataset[100]

    assert sample.graph["request"].num_nodes == 16
    assert sample.target_index == 15


def test_first_request():
    dataset = DPIGraphDataset(simulate())

    sample = dataset[0]

    assert sample.graph["request"].num_nodes == 1
    assert sample.target_index == 0


def test_target_alignment():
    result = simulate()
    dataset = DPIGraphDataset(result)

    sample = dataset[20]

    assert sample.event_id == result.events[20].event_id
    assert sample.binary_label == result.labels[20].binary_label


def test_no_labels_in_graph():
    dataset = DPIGraphDataset(simulate())

    sample = dataset[10]

    for node_type in sample.graph.node_types:
        assert "y" not in sample.graph[node_type]
        assert "threat_class" not in sample.graph[node_type]


def test_future_changes_do_not_affect_sample():
    result = simulate()

    changed = replace(
        result.events[30],
        amount_minor=999999,
    )

    modified = replace(
        result,
        events=(
            result.events[:30]
            + (changed,)
            + result.events[31:]
        ),
    )

    first = DPIGraphDataset(result)[20]
    second = DPIGraphDataset(modified)[20]

    for node_type in first.graph.node_types:
        assert torch.equal(
            first.graph[node_type].x,
            second.graph[node_type].x,
        )

    for edge_type in first.graph.edge_types:
        assert torch.equal(
            first.graph[edge_type].edge_index,
            second.graph[edge_type].edge_index,
        )


def test_invalid_history_window():
    with pytest.raises(ValueError):
        DPIGraphDataset(
            simulate(), history_window=0
        )


def test_invalid_target_index():
    with pytest.raises(ValueError):
        DPIGraphDataset(simulate(), [-1])
