import math

import pytest
import torch

from risk.cortex.explainability.gradients import (
    integrated_gradients,
)
from risk.cortex.tests.test_prism_context import prism_fixture


class LinearScorer(torch.nn.Module):

    def step(self, frame, memory):
        return (
            2 * frame.graph["request"].x[:, 0].sum()
        )


def test_linear_completeness():
    _, stream = prism_fixture()

    model = LinearScorer()
    model.eval()

    result = integrated_gradients(
        model,
        stream.frames[0],
        {},
        steps=8,
    )

    assert result["completeness_error"] < 1e-5


def test_hgt_feature_attribution():
    model, stream = prism_fixture()

    result = integrated_gradients(
        model,
        stream.frames[0],
        {},
        steps=8,
    )

    assert len(result["feature_importance"]) == 8
    assert len(result["entity_type_importance"]) == 8

    assert math.isfinite(
        result["completeness_error"]
    )


def test_graph_and_memory_unchanged():
    model, stream = prism_fixture()

    frame = stream.frames[0]

    original = {
        name: value.clone()
        for name, value in frame.graph.x_dict.items()
    }

    memory = {}

    integrated_gradients(
        model, frame, memory, steps=4
    )

    assert memory == {}

    for name, value in original.items():
        assert torch.equal(
            frame.graph[name].x,
            value,
        )

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_invalid_integration_steps():
    model, stream = prism_fixture()

    with pytest.raises(ValueError):
        integrated_gradients(
            model, stream.frames[0], {}, steps=0
        )
