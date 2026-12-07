"""Synthetic relational threat campaigns."""

from dataclasses import dataclass
from random import Random

from risk.cortex.data.labels import ThreatType
from risk.cortex.data.population import Citizen, Population
from risk.cortex.data.behavior import choose_institution


@dataclass(frozen=True, slots=True)
class CampaignInteraction:
    citizen: Citizen
    device_id: str
    institution_id: str


def coordinated_fraud(rng: Random, population: Population):
    owner = rng.choice(population.citizens)

    candidates = [
        citizen
        for citizen in population.citizens
        if citizen != owner
    ]

    targets = rng.sample(candidates, 3)

    return tuple(
        CampaignInteraction(
            citizen=citizen,
            device_id=owner.personal_device,
            institution_id=choose_institution(
                rng, citizen, population
            ),
        )
        for citizen in targets
    )


def credential_misuse(rng: Random, population: Population):
    victim, other = rng.sample(population.citizens, 2)

    return tuple(
        CampaignInteraction(
            citizen=victim,
            device_id=other.personal_device,
            institution_id=choose_institution(
                rng, victim, population
            ),
        )
        for _ in range(3)
    )


def institutional_collusion(
    rng: Random,
    population: Population,
):
    institutions = rng.sample(
        population.institutions, 2
    )

    citizens = rng.sample(
        population.citizens, 3
    )

    return tuple(
        CampaignInteraction(
            citizen=citizen,
            device_id=citizen.personal_device,
            institution_id=institutions[i % 2],
        )
        for i, citizen in enumerate(citizens)
    )


CAMPAIGN_GENERATORS = {
    ThreatType.COORDINATED_FRAUD: coordinated_fraud,
    ThreatType.CREDENTIAL_MISUSE: credential_misuse,
    ThreatType.INSTITUTIONAL_COLLUSION: institutional_collusion,
}


def create_campaign(
    rng: Random,
    population: Population,
    threat_type: ThreatType,
):
    if threat_type not in CAMPAIGN_GENERATORS:
        raise ValueError("Unsupported threat campaign")

    return CAMPAIGN_GENERATORS[threat_type](
        rng, population
    )
