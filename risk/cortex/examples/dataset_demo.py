"""Demonstrate the complete EMPIRIA training-data pipeline."""

from collections import Counter

import torch
from torch.utils.data import DataLoader

from risk.cortex.data.simulator import simulate
from risk.cortex.data.splits import temporal_split
from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.batching import (
    collate_graphs,
    target_logits,
)
from risk.cortex.models.hgt import SentinelHGT
from risk.cortex.training.losses import (
    create_risk_loss,
    positive_class_weight,
)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    result = simulate()
    split = temporal_split(result)

    print("=" * 60)
    print("SENTINEL EMPIRIA")
    print("=" * 60)

    print("\nDATASET PARTITIONS")

    for name, indices in (
        ("Training", split.train),
        ("Validation", split.validation),
        ("Testing", split.test),
    ):
        distribution = Counter(
            result.labels[i].threat_type.value
            for i in indices
        )

        print(f"\n{name}: {len(indices)} events")

        for threat, count in distribution.items():
            print(f"  {threat}: {count}")

    training = DPIGraphDataset(
        result,
        split.train,
        history_window=64,
    )

    loader = DataLoader(
        training,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_graphs,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
    )

    model = SentinelHGT()

    labels = training.binary_labels()

    criterion = create_risk_loss(labels)

    print("\nTRAINING CONFIGURATION")
    print("History window:", training.history_window)
    print("Batch size:", 4)

    print(
        "Positive class weight:",
        positive_class_weight(labels).item(),
    )

    batch = next(iter(loader))

    logits = target_logits(model, batch)

    loss = criterion(
        logits,
        batch.binary_labels,
    )

    loss.backward()

    print("\nNEURAL BATCH")
    print("Graphs:", batch.graph.num_graphs)
    print("Total nodes:", batch.graph.num_nodes)
    print("Total edges:", batch.graph.num_edges)
    print("Output shape:", logits.shape)
    print("Initial loss:", loss.item())

    print("\nEMPIRIA PIPELINE: SUCCESS")
    print("Model remains untrained.")


if __name__ == "__main__":
    main()
