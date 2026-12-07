import torch

from risk.cortex.graph.sample import create_sample_graph
from risk.cortex.graph.schema import NODE_TYPES, EDGE_TYPES
from risk.cortex.models.hgt import SentinelHGT

torch.set_num_threads(2)


def test_graph_schema():
    graph = create_sample_graph()

    assert set(graph.node_types) == set(NODE_TYPES)
    assert set(graph.edge_types) == set(EDGE_TYPES)
    assert graph.num_nodes == 102
    assert graph.num_edges == 640
    assert graph.validate()


def test_forward_pass():
    graph = create_sample_graph()
    model = SentinelHGT()

    logits = model(graph)

    assert logits.shape == (24,)
    assert torch.isfinite(logits).all()


def test_risk_probability():
    graph = create_sample_graph()
    model = SentinelHGT()

    model.eval()

    probabilities = model.predict_risk(graph)

    assert probabilities.shape == (24,)
    assert torch.all(probabilities >= 0)
    assert torch.all(probabilities <= 1)


def test_backward_pass():
    graph = create_sample_graph()
    model = SentinelHGT()

    logits = model(graph)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        graph["request"].y,
    )

    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients
    assert all(
        torch.isfinite(gradient).all()
        for gradient in gradients
    )
    assert any(
        torch.count_nonzero(gradient).item() > 0
        for gradient in gradients
    )


def test_parameter_update():
    graph = create_sample_graph()
    model = SentinelHGT()

    optimizer = torch.optim.AdamW(model.parameters())

    before = model.risk_head[-1].weight.detach().clone()

    optimizer.zero_grad()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(graph),
        graph["request"].y,
    )

    loss.backward()
    optimizer.step()

    after = model.risk_head[-1].weight.detach()

    assert not torch.equal(before, after)


def test_deterministic_evaluation():
    graph = create_sample_graph()
    model = SentinelHGT()
    model.eval()

    first = model.predict_risk(graph)
    second = model.predict_risk(graph)

    assert torch.allclose(first, second)
