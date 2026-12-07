"""Restore trusted CHRONOS research checkpoints."""

import torch

from risk.cortex.models.chronos import ChronosHGT


def load_temporal_checkpoint(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["model_name"] not in (
        "chronos_memory",
        "chronos_reset",
    ):
        raise ValueError("Unsupported temporal checkpoint")

    model = ChronosHGT(
        hidden_dim=checkpoint["hidden_dim"],
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint
