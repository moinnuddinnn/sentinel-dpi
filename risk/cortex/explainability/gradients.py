"""Integrated Gradients over heterogeneous graph features."""

import torch

from risk.cortex.graph.features import FEATURE_NAMES

from risk.cortex.explainability.context import (
    clone_frame,
    differentiable_logit,
    score,
)


@torch.enable_grad()
def integrated_gradients(
    model,
    frame,
    memory,
    steps=32,
):
    if type(steps) is not int or steps < 1:
        raise ValueError("Invalid integration steps")

    original = {
        name: value.detach().clone()
        for name, value in frame.graph.x_dict.items()
    }

    node_types = tuple(original)

    accumulated = {
        name: torch.zeros_like(value)
        for name, value in original.items()
    }

    baseline = clone_frame(frame)

    for name in node_types:
        baseline.graph[name].x.zero_()

    baseline_score = score(
        model, baseline, memory
    )

    original_score = score(
        model, frame, memory
    )

    for step in range(steps + 1):
        alpha = step / steps

        modified = clone_frame(frame)

        inputs = []

        for name in node_types:
            value = (
                original[name] * alpha
            ).detach().requires_grad_(True)

            modified.graph[name].x = value

            inputs.append(value)

        logit = differentiable_logit(
            model, modified, memory
        )

        gradients = torch.autograd.grad(
            logit,
            inputs,
            allow_unused=True,
        )

        weight = (
            0.5
            if step in (0, steps)
            else 1.0
        )

        for name, gradient in zip(
            node_types, gradients
        ):
            if gradient is not None:
                accumulated[name] += (
                    weight * gradient.detach()
                )

    attributions = {
        name: original[name] * (
            accumulated[name] / steps
        )
        for name in node_types
    }

    total = sum(
        values.sum().item()
        for values in attributions.values()
    )

    difference = original_score - baseline_score

    feature_importance = []

    for index, feature in enumerate(FEATURE_NAMES):
        signed = sum(
            values[:, index].sum().item()
            for values in attributions.values()
        )

        magnitude = sum(
            values[:, index].abs().sum().item()
            for values in attributions.values()
        )

        feature_importance.append({
            "feature": feature,
            "signed_attribution": signed,
            "absolute_attribution": magnitude,
        })

    feature_importance.sort(
        key=lambda row: row["absolute_attribution"],
        reverse=True,
    )

    entity_type_importance = [
        {
            "node_type": name,
            "signed_attribution": values.sum().item(),
            "absolute_attribution": values.abs().sum().item(),
        }
        for name, values in attributions.items()
    ]

    entity_type_importance.sort(
        key=lambda row: row["absolute_attribution"],
        reverse=True,
    )

    return {
        "method": "integrated_gradients",
        "reference": "zero_features_fixed_graph_and_memory",
        "steps": steps,
        "original_logit": original_score,
        "baseline_logit": baseline_score,
        "attribution_sum": total,
        "completeness_error": abs(total - difference),
        "feature_importance": feature_importance,
        "entity_type_importance": entity_type_importance,
    }
