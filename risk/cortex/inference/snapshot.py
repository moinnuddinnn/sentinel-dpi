"""Risk inference for event-driven graph snapshots."""

import torch


@torch.no_grad()
def predict_snapshot(model, snapshot):
    if model.training:
        raise ValueError("Model must be in evaluation mode")

    logits = model(snapshot.graph)

    target_logit = logits[snapshot.target_index]

    if not torch.isfinite(target_logit):
        raise ValueError("Nonfinite risk logit")

    probability = torch.sigmoid(target_logit)

    return float(probability.item())
