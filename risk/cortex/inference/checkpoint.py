"""Restore trusted local CORTEX research checkpoints."""

import torch

from risk.cortex.models.factory import create_model


def load_checkpoint(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    model = create_model(
        checkpoint["model_name"],
        hidden_dim=checkpoint["hidden_dim"],
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint
