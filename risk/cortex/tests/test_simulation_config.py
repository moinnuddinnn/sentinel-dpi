import pytest

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.labels import ThreatType, ThreatLabel


def test_default_configuration():
    config = SimulationConfig()

    assert config.event_count == 240
    assert config.malicious_event_count == 36
    assert config.attack_prevalence == 0.15


def test_invalid_population():
    with pytest.raises(ValueError):
        SimulationConfig(citizen_count=2)


def test_invalid_campaign_count():
    with pytest.raises(ValueError):
        SimulationConfig(event_count=12, attack_campaigns=3)


def test_binary_labels():
    normal = ThreatLabel("r1", ThreatType.BENIGN)

    attack = ThreatLabel(
        "r2", ThreatType.CREDENTIAL_MISUSE, "campaign-1"
    )

    assert normal.binary_label == 0
    assert attack.binary_label == 1


def test_attack_requires_campaign():
    with pytest.raises(ValueError):
        ThreatLabel("r1", ThreatType.COORDINATED_FRAUD)
