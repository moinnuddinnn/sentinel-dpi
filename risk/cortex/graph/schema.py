"""Typed graph schema for SENTINEL CORTEX."""

NODE_TYPES = (
    "citizen",
    "device",
    "institution",
    "credential",
    "session",
    "consent",
    "request",
    "resource",
)

FEATURE_DIMENSIONS = {
    node_type: 8 for node_type in NODE_TYPES
}

FORWARD_EDGE_TYPES = (
    ("citizen", "uses", "device"),
    ("citizen", "holds", "credential"),
    ("citizen", "grants", "consent"),
    ("credential", "issued_by", "institution"),
    ("device", "hosts", "session"),
    ("session", "presents", "credential"),
    ("session", "initiates", "request"),
    ("institution", "submits", "request"),
    ("consent", "authorizes", "request"),
    ("request", "targets", "resource"),
)

REVERSE_EDGE_TYPES = tuple(
    (destination, "rev_" + relation, source)
    for source, relation, destination in FORWARD_EDGE_TYPES
)

EDGE_TYPES = FORWARD_EDGE_TYPES + REVERSE_EDGE_TYPES


def metadata():
    return list(NODE_TYPES), list(EDGE_TYPES)
