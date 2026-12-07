"""Chronological neural training with truncated BPTT."""

import numpy as np
import torch

from sklearn.metrics import average_precision_score

from risk.cortex.models.chronos import detach_memory
from risk.cortex.training.losses import create_risk_loss


def train_temporal_epoch(
    model,
    stream,
    optimizer,
    criterion,
    chunk_size=8,
    use_memory=True,
):
    if chunk_size < 1:
        raise ValueError("Invalid chunk size")

    if stream.targets[0] != 0:
        raise ValueError(
            "Training stream must begin at its first event"
        )

    model.train()

    memory = {}
    total_loss = 0.0

    for start in range(
        0, len(stream.targets), chunk_size
    ):
        end = min(
            start + chunk_size,
            len(stream.targets),
        )

        optimizer.zero_grad(set_to_none=True)

        logits = []

        for index in stream.targets[start:end]:
            logit = model.step(
                stream.frames[index],
                memory,
                use_memory=use_memory,
            )

            logits.append(logit)

        predictions = torch.stack(logits)

        labels = predictions.new_tensor(
            stream.labels[start:end]
        )

        loss = criterion(
            predictions,
            labels,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Nonfinite temporal training loss"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        detach_memory(memory)

        total_loss += loss.item() * (end - start)

    return total_loss / len(stream.targets)


@torch.no_grad()
def collect_temporal_predictions(
    model,
    stream,
    use_memory=True,
):
    model.eval()

    memory = {}
    predictions = []

    start = stream.targets[0]

    for index, frame in enumerate(stream.frames):
        logit = model.step(
            frame,
            memory,
            use_memory=use_memory,
        )

        if not torch.isfinite(logit):
            raise RuntimeError(
                "Nonfinite temporal prediction"
            )

        # Earlier frames warm the memory.
        # Only target frames contribute evaluation outputs.
        if index >= start:
            predictions.append(logit.item())

    return (
        np.asarray(predictions, dtype=float),
        np.asarray(stream.labels, dtype=int),
    )


def fit_temporal(
    model,
    training,
    validation,
    epochs=10,
    patience=4,
    chunk_size=8,
    learning_rate=0.001,
    seed=42,
    use_memory=True,
    verbose=True,
):
    if epochs < 1 or patience < 1:
        raise ValueError("Invalid training configuration")

    torch.manual_seed(seed)

    criterion = create_risk_loss(training.labels)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        loss = train_temporal_epoch(
            model,
            training,
            optimizer,
            criterion,
            chunk_size=chunk_size,
            use_memory=use_memory,
        )

        logits, labels = collect_temporal_predictions(
            model,
            validation,
            use_memory=use_memory,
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
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            stale = 0

        else:
            stale += 1

        if stale >= patience:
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
