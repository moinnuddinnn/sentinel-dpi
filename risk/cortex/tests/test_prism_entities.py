import math

import torch

from risk.cortex.explainability.entities import explain_entities

from risk.cortex.tests.test_prism_context import prism_fixture
from risk.cortex.tests.test_multitask_model import example_stream


def test_entity_feature_explanations():
    model, stream = prism_fixture()

    result = explain_entities(
        model, stream.frames[0], {}
    )

    assert len(result["entities"]) == 7

    assert all(
        math.isfinite(row["feature_influence"])
        for row in result["entities"]
    )


def test_unseen_entity_has_no_memory_attribution():
    model, stream = prism_fixture()

    result = explain_entities(
        model, stream.frames[0], {}
    )

    assert all(
        row["memory_influence"] is None
        for row in result["entities"]
    )


def test_temporal_memory_attribution():
    model, _ = prism_fixture()

    stream = example_stream()
    memory = {}

    with torch.no_grad():
        model.step(stream.frames[0], memory)

    result = explain_entities(
        model, stream.frames[1], memory
    )

    assert any(
        row["memory_influence"] is not None
        for row in result["entities"]
    )


def test_memory_preserved():
    model, _ = prism_fixture()

    stream = example_stream()
    memory = {}

    with torch.no_grad():
        model.step(stream.frames[0], memory)

    before = {
        key: (hidden.clone(), timestamp)
        for key, (hidden, timestamp) in memory.items()
    }

    explain_entities(
        model, stream.frames[1], memory
    )

    assert memory.keys() == before.keys()

    for key, (hidden, timestamp) in before.items():
        assert torch.equal(
            memory[key][0], hidden
        )

        assert memory[key][1] == timestamp
