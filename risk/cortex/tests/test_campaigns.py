from random import Random

import pytest

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.population import create_population
from risk.cortex.data.labels import ThreatType
from risk.cortex.data.campaigns import create_campaign


def test_coordinated_fraud_structure():
    population = create_population(SimulationConfig())

    campaign = create_campaign(
        Random(42),
        population,
        ThreatType.COORDINATED_FRAUD,
    )

    assert len(campaign) == 3

    assert len({
        item.citizen.citizen_id
        for item in campaign
    }) == 3

    assert len({
        item.device_id
        for item in campaign
    }) == 1


def test_credential_misuse_structure():
    population = create_population(SimulationConfig())

    campaign = create_campaign(
        Random(42),
        population,
        ThreatType.CREDENTIAL_MISUSE,
    )

    assert len({
        item.citizen.credential_id
        for item in campaign
    }) == 1

    assert all(
        item.device_id != item.citizen.personal_device
        for item in campaign
    )


def test_institutional_collusion_structure():
    population = create_population(SimulationConfig())

    campaign = create_campaign(
        Random(42),
        population,
        ThreatType.INSTITUTIONAL_COLLUSION,
    )

    assert len({
        item.institution_id
        for item in campaign
    }) == 2

    assert len({
        item.citizen.citizen_id
        for item in campaign
    }) == 3


def test_campaign_reuses_population_devices():
    population = create_population(SimulationConfig())

    for threat_type in ThreatType:
        if threat_type == ThreatType.BENIGN:
            continue

        campaign = create_campaign(
            Random(42), population, threat_type
        )

        assert all(
            item.device_id in population.devices
            for item in campaign
        )


def test_invalid_campaign_rejected():
    population = create_population(SimulationConfig())

    with pytest.raises(ValueError):
        create_campaign(
            Random(42),
            population,
            ThreatType.BENIGN,
        )
