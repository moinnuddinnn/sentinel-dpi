"""Chronological multi-task training with truncated BPTT."""

import numpy as np
import torch

from sklearn.metrics import average_precision_score

from risk.cortex.models.chronos import detach_memory
from risk.cortex.training.losses import create_risk_loss
from risk.cortex.training.multitask_loss import multitask_loss


def train_epoch(
    model,
    stream,
    optimizer,
    criterion,
    chunk_size=8,
    class_weight=0.5,
    link_weight=0.2,
):
    base = stream.temporal

    if chunk_size < 1:
        raise ValueError("Invalid chunk size")

    if base.targets[0] != 0:
        raise ValueError(
            "Training must start at the first observation"
        )

    model.train()

    memory = {}
    total_loss = 0.0
    total_examples = 0

    for start in range(0, len(base.targets), chunk_size):
        end = min(
            start + chunk_size,
            len(base.targets),
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = [
            model.step_multitask(
                base.frames[index], memory
            )
            for index in base.targets[start:end]
        ]

        loss, _ = multitask_loss(
            outputs,
            base.labels[start:end],
            stream.threat_classes[start:end],
            criterion,
            class_weight=class_weight,
            link_weight=link_weight,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite multi-task loss")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        detach_memory(memory)

        total_loss += loss.item() * len(outputs)
        total_examples += len(outputs)

    return total_loss / total_examples


@torch.no_grad()
def collect_predictions(model, stream):
    model.eval()

    base = stream.temporal
    memory = {}

    risks = []
    classes = []
    surprises = []
    link_correct = []

    for index, frame in enumerate(base.frames):
        output = model.step_multitask(frame, memory)

        if index < base.targets[0]:
            continue

        if not torch.isfinite(output.risk_logit):
            raise RuntimeError("Nonfinite risk output")

        if not torch.isfinite(output.threat_logits).all():
            raise RuntimeError("Nonfinite threat output")

        risks.append(output.risk_logit.item())

        classes.append(
            output.threat_logits.cpu().numpy()
        )

        if output.link_logits is not None:
            log_probabilities = torch.log_softmax(
                output.link_logits, dim=0
            )

            if not torch.isfinite(log_probabilities).all():
                raise RuntimeError("Nonfinite link output")

            surprises.append(
                -log_probabilities[
                    output.link_target
                ].item()
            )

            link_correct.append(
                int(
                    output.link_logits.argmax().item()
                    == output.link_target
                )
            )

    return {
        "risk_logits": np.asarray(risks),
        "binary_labels": np.asarray(base.labels),
        "class_logits": np.asarray(classes),
        "threat_classes": np.asarray(stream.threat_classes),
        "link_surprise": np.asarray(surprises),
        "link_correct": np.asarray(link_correct),
    }


def fit_multitask(
    model,
    training,
    validation,
    epochs=10,
    patience=4,
    chunk_size=8,
    learning_rate=0.001,
    class_weight=0.5,
    link_weight=0.2,
    seed=42,
    verbose=True,
):
    if epochs < 1 or patience < 1:
        raise ValueError("Invalid training configuration")

    torch.manual_seed(seed)

    criterion = create_risk_loss(
        training.temporal.labels
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    best_score = float("-inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        loss = train_epoch(
            model,
            training,
            optimizer,
            criterion,
            chunk_size=chunk_size,
            class_weight=class_weight,
            link_weight=link_weight,
        )

        predictions = collect_predictions(
            model, validation
        )

        labels = predictions["binary_labels"]

        if set(np.unique(labels)) != {0, 1}:
            raise ValueError(
                "Validation requires both binary classes"
            )

        score = float(
            average_precision_score(
                labels,
                predictions["risk_logits"],
            )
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
            break

    model.load_state_dict(best_state)
    model.eval()

    return {
        "best_epoch": best_epoch,
        "best_validation_ap": best_score,
        "history": history,
    }
