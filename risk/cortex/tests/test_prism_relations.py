import math

import pytest
import torch

from risk.cortex.explainability.relations import (
    mask_relations,
    explain_relations,
)
from risk.cortex.tests.test_prism_context import prism_fixture


def test_bidirectional_removal():
    _, stream = prism_fixture()

    frame = stream.frames[0]

    forward = (
        "citizen", "uses", "device"
    )

    reverse = (
        "device", "rev_uses", "citizen"
    )

    modified = mask_relations(
        frame, [forward]
    )

    assert modified.graph[forward].edge_index.numel() == 0
    assert modified.graph[reverse].edge_index.numel() == 0

    assert frame.graph[forward].edge_index.numel() > 0
    assert frame.graph[reverse].edge_index.numel() > 0


def test_other_relationships_preserved():
    _, stream = prism_fixture()

    frame = stream.frames[0]

    relation = (
        "request", "targets", "resource"
    )

    modified = mask_relations(
        frame,
        [("citizen", "uses", "device")],
    )

    assert torch.equal(
        modified.graph[relation].edge_index,
        frame.graph[relation].edge_index,
    )


def test_relationship_explanations():
    model, stream = prism_fixture()

    result = explain_relations(
        model, stream.frames[0], {}
    )

    assert len(result["relations"]) == 10

    assert all(
        math.isfinite(row["signed_influence"])
        for row in result["relations"]
    )


def test_invalid_relation():
    _, stream = prism_fixture()

    with pytest.raises(ValueError):
        mask_relations(
            stream.frames[0],
            [("unknown", "unknown", "unknown")],
        )
