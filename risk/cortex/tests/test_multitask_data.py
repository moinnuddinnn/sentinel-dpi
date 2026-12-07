from risk.cortex.data.dataset import (
    DPIGraphDataset,
    THREAT_CLASSES,
)
from risk.cortex.data.simulator import simulate
from risk.cortex.data.multitask import (
    prepare_multitask_stream,
)


def test_multitask_alignment():
    result = simulate()

    dataset = DPIGraphDataset(
        result,
        target_indices=range(12),
        history_window=4,
    )

    stream = prepare_multitask_stream(dataset)

    assert len(stream.threat_classes) == 12

    assert stream.threat_classes == tuple(
        THREAT_CLASSES[label.threat_type]
        for label in result.labels[:12]
    )


def test_binary_class_consistency():
    stream = prepare_multitask_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(20),
            history_window=4,
        )
    )

    assert all(
        binary == int(category != 0)
        for binary, category in zip(
            stream.temporal.labels,
            stream.threat_classes,
        )
    )


def test_multitask_warmup():
    stream = prepare_multitask_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(10, 15),
            history_window=4,
        )
    )

    assert len(stream.temporal.frames) == 15
    assert len(stream.threat_classes) == 5


def test_labels_not_in_graph():
    stream = prepare_multitask_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(3),
        )
    )

    for frame in stream.temporal.frames:
        for node_type in frame.graph.node_types:
            assert "y" not in frame.graph[node_type]
            assert "threat_class" not in frame.graph[node_type]
