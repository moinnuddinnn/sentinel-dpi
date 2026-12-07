import pytest
import torch

from risk.cortex.graph.sample import create_sample_graph
from risk.cortex.models.common import (
    homogeneous_graph,
    neighborhood_features,
)
from risk.cortex.models.baselines import (
    LogisticBaseline,
    MLPBaseline,
)

torch.set_num_threads(2)


def test_homogeneous_graph():
    graph = create_sample_graph()

    x, edges, relations, request_slice = homogeneous_graph(graph)

    assert x.shape == (102, 16)
    assert edges.shape == (2, 640)
    assert relations.shape == (640,)
    assert x[request_slice].shape == (24, 16)


def test_neighborhood_features():
    features = neighborhood_features(
        create_sample_graph()
    )

    assert features.shape == (24, 48)
    assert torch.isfinite(features).all()


@pytest.mark.parametrize(
    "model_class",
    [LogisticBaseline, MLPBaseline],
)
def test_baseline_training(model_class):
    graph = create_sample_graph()
    model = model_class()

    logits = model(graph)

    assert logits.shape == (24,)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        graph["request"].y,
    )

    loss.backward()

    assert torch.isfinite(loss)

    assert any(
        p.grad is not None
        and torch.count_nonzero(p.grad).item() > 0
        for p in model.parameters()
    )
