"""Isolated neural scoring for PRISM explanations."""

import torch

from dataclasses import replace


def clone_memory(memory):
    return {
        key: (hidden.detach().clone(), timestamp)
        for key, (hidden, timestamp) in memory.items()
    }


def clone_frame(frame):
    return replace(
        frame,
        graph=frame.graph.clone(),
    )


def require_eval(model):
    if any(module.training for module in model.modules()):
        raise ValueError("Explanation requires evaluation mode")


def differentiable_logit(model, frame, memory):
    require_eval(model)

    logit = model.step(
        frame,
        clone_memory(memory),
    )

    if logit.ndim != 0:
        raise ValueError("Expected scalar risk logit")

    if not torch.isfinite(logit):
        raise ValueError("Nonfinite explanation score")

    return logit


@torch.no_grad()
def score(model, frame, memory):
    return float(
        differentiable_logit(
            model, frame, memory
        ).item()
    )
