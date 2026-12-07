"""Observable behavior shared by legitimate and malicious events."""

from random import Random

from risk.cortex.data.events import DPIEvent
from risk.cortex.data.population import Citizen, Population


def choose_device(rng: Random, citizen: Citizen):
    if rng.random() < 0.20:
        return citizen.shared_device

    return citizen.personal_device


def choose_institution(
    rng: Random,
    citizen: Citizen,
    population: Population,
):
    if rng.random() < 0.15:
        return rng.choice(population.institutions)

    return rng.choice(citizen.preferred_institutions)


def create_observation(
    rng: Random,
    index: int,
    timestamp_ms: int,
    citizen: Citizen,
    device_id: str,
    institution_id: str,
):
    amount = max(
        100,
        int(rng.lognormvariate(7.4, 0.65)),
    )

    failures = rng.choices(
        population=[0, 1, 2, 3],
        weights=[0.80, 0.14, 0.05, 0.01],
        k=1,
    )[0]

    return DPIEvent(
        event_id=f"request-{index:06d}",
        timestamp_ms=timestamp_ms,
        citizen_id=citizen.citizen_id,
        device_id=device_id,
        institution_id=institution_id,
        issuer_id=citizen.issuer_id,
        credential_id=citizen.credential_id,
        session_id=f"session-{index:06d}",
        consent_id=f"consent-{citizen.citizen_id}-{institution_id}",
        resource_id=f"resource-{citizen.citizen_id}",
        amount_minor=amount,
        failed_attempts=failures,
        mfa_verified=rng.random() < 0.92,
    )
