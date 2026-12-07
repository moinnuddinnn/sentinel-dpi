"""Validated synthetic DPI interaction events."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DPIEvent:
    event_id: str
    timestamp_ms: int

    citizen_id: str
    device_id: str
    institution_id: str
    issuer_id: str
    credential_id: str
    session_id: str
    consent_id: str
    resource_id: str

    amount_minor: int = 0
    failed_attempts: int = 0
    mfa_verified: bool = False

    def __post_init__(self):
        identifiers = (
            self.event_id,
            self.citizen_id,
            self.device_id,
            self.institution_id,
            self.issuer_id,
            self.credential_id,
            self.session_id,
            self.consent_id,
            self.resource_id,
        )

        if any(
            not isinstance(value, str) or not value.strip()
            for value in identifiers
        ):
            raise ValueError("Identifiers must be nonempty strings")

        for name in (
            "timestamp_ms",
            "amount_minor",
            "failed_attempts",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{name} must be a nonnegative integer"
                )

        if type(self.mfa_verified) is not bool:
            raise ValueError("mfa_verified must be Boolean")
