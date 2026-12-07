"""Reproducible chronological DPI threat simulation."""

from dataclasses import dataclass
from random import Random

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.events import DPIEvent
from risk.cortex.data.labels import ThreatType, ThreatLabel
from risk.cortex.data.population import create_population
from risk.cortex.data.behavior import (
    choose_device,
    choose_institution,
    create_observation,
)
from risk.cortex.data.campaigns import create_campaign


@dataclass(frozen=True, slots=True)
class SimulationResult:
    events: tuple[DPIEvent, ...]
    labels: tuple[ThreatLabel, ...]


def simulate(config=None):
    if config is None:
        config = SimulationConfig()

    rng = Random(config.seed)
    population = create_population(config)

    threat_types = (
        ThreatType.COORDINATED_FRAUD,
        ThreatType.CREDENTIAL_MISUSE,
        ThreatType.INSTITUTIONAL_COLLUSION,
    )

    selected_blocks = sorted(
        rng.sample(
            range(config.event_count // 6),
            config.attack_campaigns,
        )
    )

    scheduled = {}

    for campaign_index, block in enumerate(selected_blocks):
        threat_type = threat_types[
            campaign_index % len(threat_types)
        ]

        campaign_id = f"campaign-{campaign_index:06d}"

        interactions = create_campaign(
            rng, population, threat_type
        )

        positions = sorted(
            rng.sample(
                range(block * 6, block * 6 + 6),
                3,
            )
        )

        for position, interaction in zip(
            positions, interactions
        ):
            scheduled[position] = (
                interaction,
                threat_type,
                campaign_id,
            )

    events = []
    labels = []

    timestamp_ms = 1700000000000

    for index in range(config.event_count):
        timestamp_ms += rng.randint(15000, 180000)

        if index in scheduled:
            interaction, threat_type, campaign_id = scheduled[index]

            citizen = interaction.citizen
            device_id = interaction.device_id
            institution_id = interaction.institution_id

        else:
            citizen = rng.choice(population.citizens)

            device_id = choose_device(rng, citizen)

            institution_id = choose_institution(
                rng, citizen, population
            )

            threat_type = ThreatType.BENIGN
            campaign_id = None

        event = create_observation(
            rng,
            index,
            timestamp_ms,
            citizen,
            device_id,
            institution_id,
        )

        label = ThreatLabel(
            event_id=event.event_id,
            threat_type=threat_type,
            campaign_id=campaign_id,
        )

        events.append(event)
        labels.append(label)

    return SimulationResult(
        events=tuple(events),
        labels=tuple(labels),
    )
