"""Persistent synthetic entities for DPI simulations."""

from dataclasses import dataclass
from random import Random

from risk.cortex.data.config import SimulationConfig


@dataclass(frozen=True, slots=True)
class Citizen:
    citizen_id: str
    credential_id: str
    personal_device: str
    shared_device: str
    issuer_id: str
    preferred_institutions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Population:
    citizens: tuple[Citizen, ...]
    institutions: tuple[str, ...]
    issuers: tuple[str, ...]
    devices: tuple[str, ...]


def create_population(config: SimulationConfig):
    rng = Random(config.seed)

    institutions = tuple(
        f"institution-{i:04d}"
        for i in range(config.institution_count)
    )

    issuers = tuple(
        f"institution-{config.institution_count + i:04d}"
        for i in range(2)
    )

    personal_devices = tuple(
        f"device-{i:04d}"
        for i in range(config.citizen_count)
    )

    shared_devices = tuple(
        f"device-{config.citizen_count + i:04d}"
        for i in range((config.citizen_count + 5) // 6)
    )

    citizens = []

    for i in range(config.citizen_count):
        citizens.append(
            Citizen(
                citizen_id=f"citizen-{i:04d}",
                credential_id=f"credential-{i:04d}",
                personal_device=personal_devices[i],
                shared_device=shared_devices[i // 6],
                issuer_id=rng.choice(issuers),
                preferred_institutions=tuple(
                    rng.sample(institutions, 2)
                ),
            )
        )

    return Population(
        citizens=tuple(citizens),
        institutions=institutions,
        issuers=issuers,
        devices=personal_devices + shared_devices,
    )
