import torch

from torch.utils.data import DataLoader

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.simulator import simulate
from risk.cortex.data.batching import (
    collate_graphs,
    target_logits,
)
from risk.cortex.models.hgt import SentinelHGT


torch.set_num_threads(2)


def test_batch_target_offsets():
    dataset = DPIGraphDataset(simulate())

    batch = collate_graphs([
        dataset[3],
        dataset[5],
    ])

    assert batch.target_indices.tolist() == [3, 9]


def test_batch_label_alignment():
    dataset = DPIGraphDataset(simulate())

    examples = [
        dataset[3],
        dataset[5],
    ]

    batch = collate_graphs(examples)

    assert batch.binary_labels.tolist() == [
        e.binary_label for e in examples
    ]


def test_batch_contains_independent_graphs():
    dataset = DPIGraphDataset(simulate())

    batch = collate_graphs([
        dataset[3],
        dataset[5],
    ])

    assert batch.graph.num_graphs == 2

    for edge_type in batch.graph.edge_types:
        source, _, destination = edge_type

        edges = batch.graph[edge_type].edge_index

        source_batch = batch.graph[source].batch
        destination_batch = batch.graph[destination].batch

        assert torch.equal(
            source_batch[edges[0]],
            destination_batch[edges[1]],
        )


def test_batched_hgt_forward():
    dataset = DPIGraphDataset(simulate())

    batch = collate_graphs([
        dataset[3],
        dataset[5],
    ])

    model = SentinelHGT()
    model.eval()

    logits = target_logits(model, batch)

    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_batch_matches_individual_inference():
    dataset = DPIGraphDataset(simulate())

    examples = [
        dataset[3],
        dataset[5],
    ]

    model = SentinelHGT()
    model.eval()

    with torch.no_grad():
        individual = torch.stack([
            model(e.graph)[e.target_index]
            for e in examples
        ])

        batched = target_logits(
            model, collate_graphs(examples)
        )

    torch.testing.assert_close(
        individual,
        batched,
        atol=1e-5,
        rtol=1e-4,
    )


def test_dataloader_integration():
    dataset = DPIGraphDataset(
        simulate(),
        target_indices=range(8),
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_graphs,
        num_workers=0,
    )

    batches = list(loader)

    assert len(batches) == 2
    assert batches[0].binary_labels.shape == (4,)


def test_batched_backpropagation():
    dataset = DPIGraphDataset(simulate())

    batch = collate_graphs([
        dataset[3],
        dataset[5],
    ])

    model = SentinelHGT()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        target_logits(model, batch),
        batch.binary_labels,
    )

    loss.backward()

    gradient = model.risk_head[-1].weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
