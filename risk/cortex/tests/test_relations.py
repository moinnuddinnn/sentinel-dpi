from risk.cortex.graph.relations import extract_relations
from risk.cortex.graph.schema import FORWARD_EDGE_TYPES
from risk.cortex.tests.test_events import event


def test_relation_count():
    assert len(extract_relations(event())) == 10


def test_relation_schema():
    relations = extract_relations(event())

    actual = {
        (source[0], relation, target[0])
        for source, relation, target in relations
    }

    assert actual == set(FORWARD_EDGE_TYPES)


def test_device_relationship():
    assert (
        ("citizen", "citizen-001"),
        "uses",
        ("device", "device-001"),
    ) in extract_relations(event())


def test_request_relationship():
    assert (
        ("session", "session-001"),
        "initiates",
        ("request", "request-001"),
    ) in extract_relations(event())


def test_issuer_distinct_from_requester():
    relations = extract_relations(event())

    assert (
        ("credential", "credential-001"),
        "issued_by",
        ("institution", "issuer-001"),
    ) in relations
