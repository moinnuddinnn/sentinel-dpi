"""Shared CPU-friendly neural training engine."""

import numpy as np
import torch

from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from risk.cortex.data.batching import (
    collate_graphs,
    target_logits,
)
from risk.cortex.training.losses import create_risk_loss


def make_loader(
    dataset,
    batch_size=4,
    shuffle=False,
    seed=42,
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_graphs,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def train_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)

        logits = target_logits(model, batch)

        loss = criterion(
            logits,
            batch.binary_labels,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        count = batch.binary_labels.numel()

        total_loss += loss.item() * count
        total_examples += count

    if total_examples == 0:
        raise ValueError("Empty training loader")

    return total_loss / total_examples


@torch.no_grad()
def collect_predictions(model, loader):
    model.eval()

    predictions = []
    labels = []

    for batch in loader:
        logits = target_logits(model, batch)

        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite model predictions")

        predictions.append(
            logits.cpu().numpy()
        )

        labels.append(
            batch.binary_labels.cpu().numpy()
        )

    if not predictions:
        raise ValueError("Empty evaluation loader")

    return (
        np.concatenate(predictions),
        np.concatenate(labels),
    )


def fit(
    model,
    training,
    validation,
    training_labels,
    epochs=20,
    patience=5,
    batch_size=4,
    learning_rate=0.001,
    seed=42,
    verbose=True,
):
    if epochs < 1 or patience < 1:
        raise ValueError("Invalid training configuration")

    torch.manual_seed(seed)

    train_loader = make_loader(
        training,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    validation_loader = make_loader(
        validation,
        batch_size=batch_size,
    )

    criterion = create_risk_loss(training_labels)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    best_score = float("-inf")
    best_epoch = 0
    best_state = None

    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
        )

        logits, labels = collect_predictions(
            model,
            validation_loader,
        )

        if set(np.unique(labels)) != {0, 1}:
            raise ValueError(
                "Validation requires both binary classes"
            )

        score = float(
            average_precision_score(labels, logits)
        )

        history.append({
            "epoch": epoch,
            "training_loss": loss,
            "validation_ap": score,
        })

        if verbose:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss {loss:.5f} | "
                f"Validation AP {score:.5f}",
                flush=True,
            )

        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch

            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

            stale_epochs = 0

        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            if verbose:
                print("Early stopping triggered")

            break

    model.load_state_dict(best_state)
    model.eval()

    return {
        "best_epoch": best_epoch,
        "best_validation_ap": best_score,
        "history": history,
    }
