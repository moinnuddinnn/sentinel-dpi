"""Translate DPI interaction events into typed graph relationships."""

from risk.cortex.data.events import DPIEvent


def extract_relations(event: DPIEvent):
    return (
        (
            ("citizen", event.citizen_id),
            "uses",
            ("device", event.device_id),
        ),
        (
            ("citizen", event.citizen_id),
            "holds",
            ("credential", event.credential_id),
        ),
        (
            ("citizen", event.citizen_id),
            "grants",
            ("consent", event.consent_id),
        ),
        (
            ("credential", event.credential_id),
            "issued_by",
            ("institution", event.issuer_id),
        ),
        (
            ("device", event.device_id),
            "hosts",
            ("session", event.session_id),
        ),
        (
            ("session", event.session_id),
            "presents",
            ("credential", event.credential_id),
        ),
        (
            ("session", event.session_id),
            "initiates",
            ("request", event.event_id),
        ),
        (
            ("institution", event.institution_id),
            "submits",
            ("request", event.event_id),
        ),
        (
            ("consent", event.consent_id),
            "authorizes",
            ("request", event.event_id),
        ),
        (
            ("request", event.event_id),
            "targets",
            ("resource", event.resource_id),
        ),
    )
