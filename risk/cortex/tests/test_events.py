from dataclasses import replace

import pytest

from risk.cortex.data.events import DPIEvent


def event():
    return DPIEvent(
        event_id="request-001",
        timestamp_ms=1000,
        citizen_id="citizen-001",
        device_id="device-001",
        institution_id="bank-001",
        issuer_id="issuer-001",
        credential_id="credential-001",
        session_id="session-001",
        consent_id="consent-001",
        resource_id="resource-001",
        amount_minor=1500,
        failed_attempts=0,
        mfa_verified=True,
    )


def test_valid_event():
    value = event()
    assert value.amount_minor == 1500
    assert value.mfa_verified is True


def test_empty_identifier():
    with pytest.raises(ValueError):
        replace(event(), citizen_id="")


def test_negative_timestamp():
    with pytest.raises(ValueError):
        replace(event(), timestamp_ms=-1)


def test_negative_amount():
    with pytest.raises(ValueError):
        replace(event(), amount_minor=-100)


def test_invalid_mfa():
    with pytest.raises(ValueError):
        replace(event(), mfa_verified="yes")


def test_invalid_failure_count():
    with pytest.raises(ValueError):
        replace(event(), failed_attempts=-1)
