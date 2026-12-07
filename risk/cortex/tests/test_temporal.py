import pytest
import torch

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.simulator import simulate
from risk.cortex.data.temporal import prepare_stream


def test_temporal_frame_count():
    dataset = DPIGraphDataset(
        simulate(),
        target_indices=range(8),
        history_window=4,
    )

    stream = prepare_stream(dataset)

    assert len(stream.frames) == 8
    assert len(stream.labels) == 8
    assert len(stream.frames[0].entities) == 7


def test_historical_warmup():
    dataset = DPIGraphDataset(
        simulate(),
        target_indices=range(10, 15),
        history_window=4,
    )

    stream = prepare_stream(dataset)

    assert len(stream.frames) == 15
    assert len(stream.labels) == 5
    assert stream.targets[0] == 10


def test_causal_history_bound():
    dataset = DPIGraphDataset(
        simulate(),
        target_indices=range(10),
        history_window=4,
    )

    stream = prepare_stream(dataset)

    assert all(
        frame.graph["request"].num_nodes <= 4
        for frame in stream.frames
    )


def test_entity_reference_validity():
    dataset = DPIGraphDataset(
        simulate(),
        target_indices=range(5),
    )

    stream = prepare_stream(dataset)

    for frame in stream.frames:
        for entity in frame.entities:
            assert (
                0 <= entity.node_index
                < frame.graph[entity.node_type].num_nodes
            )


def test_noncontiguous_targets_rejected():
    dataset = DPIGraphDataset(
        simulate(),
        target_indices=[0, 2, 4],
    )

    with pytest.raises(ValueError):
        prepare_stream(dataset)
