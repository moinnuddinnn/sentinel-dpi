"""Ground-truth labels, kept separate from observable events."""

from dataclasses import dataclass
from enum import StrEnum


class ThreatType(StrEnum):
    BENIGN = "benign"
    COORDINATED_FRAUD = "coordinated_fraud"
    CREDENTIAL_MISUSE = "credential_misuse"
    INSTITUTIONAL_COLLUSION = "institutional_collusion"


@dataclass(frozen=True, slots=True)
class ThreatLabel:
    event_id: str
    threat_type: ThreatType
    campaign_id: str | None = None

    def __post_init__(self):
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError("Invalid event identifier")

        if not isinstance(self.threat_type, ThreatType):
            raise ValueError("Invalid threat type")

        if self.threat_type == ThreatType.BENIGN:
            if self.campaign_id is not None:
                raise ValueError("Benign event cannot belong to a campaign")
        elif not isinstance(self.campaign_id, str) or not self.campaign_id:
            raise ValueError("Malicious event requires a campaign")

    @property
    def malicious(self):
        return self.threat_type != ThreatType.BENIGN

    @property
    def binary_label(self):
        return int(self.malicious)
