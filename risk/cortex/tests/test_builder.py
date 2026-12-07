from dataclasses import replace

import pytest
import torch

from risk.cortex.graph.builder import build_snapshot
from risk.cortex.graph.schema import NODE_TYPES, EDGE_TYPES
from risk.cortex.tests.test_events import event


def second_event():
    return replace(
        event(),
        event_id="request-002",
        timestamp_ms=2000,
        citizen_id="citizen-002",
        credential_id="credential-002",
        session_id="session-002",
        consent_id="consent-002",
    )


def test_graph_types():
    snapshot = build_snapshot([event()], "request-001")

    assert set(snapshot.graph.node_types) == set(NODE_TYPES)
    assert set(snapshot.graph.edge_types) == set(EDGE_TYPES)


def test_single_event_graph():
    snapshot = build_snapshot([event()], "request-001")

    assert snapshot.graph.num_nodes == 9
    assert snapshot.graph.num_edges == 20


def test_shared_device():
    snapshot = build_snapshot(
        [event(), second_event()],
        "request-002",
    )

    assert snapshot.graph["citizen"].num_nodes == 2
    assert snapshot.graph["device"].num_nodes == 1

    edge_index = snapshot.graph[
        "citizen", "uses", "device"
    ].edge_index

    assert edge_index.shape == (2, 2)
    assert edge_index[1].tolist() == [0, 0]


def test_no_future_leakage():
    first = build_snapshot(
        [event()],
        "request-001",
    )

    second = build_snapshot(
        [event(), second_event()],
        "request-001",
    )

    for node_type in NODE_TYPES:
        assert torch.equal(
            first.graph[node_type].x,
            second.graph[node_type].x,
        )

    for edge_type in EDGE_TYPES:
        assert torch.equal(
            first.graph[edge_type].edge_index,
            second.graph[edge_type].edge_index,
        )


def test_target_request():
    snapshot = build_snapshot(
        [event(), second_event()],
        "request-002",
    )

    assert snapshot.target_index == 1
    assert snapshot.cutoff_ms == 2000


def test_missing_target():
    with pytest.raises(ValueError):
        build_snapshot([event()], "missing")


def test_duplicate_event():
    with pytest.raises(ValueError):
        build_snapshot(
            [event(), event(), second_event()],
            "request-002",
        )


def test_invalid_time_order():
    with pytest.raises(ValueError):
        build_snapshot(
            [second_event(), event()],
            "request-001",
        )


def test_finite_features():
    snapshot = build_snapshot(
        [event(), second_event()],
        "request-002",
    )

    for node_type in NODE_TYPES:
        assert torch.isfinite(
            snapshot.graph[node_type].x
        ).all()
