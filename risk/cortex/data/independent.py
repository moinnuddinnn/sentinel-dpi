"""Independent-population evaluation protocol."""

from dataclasses import dataclass, replace

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.loader import validate_dataset
from risk.cortex.data.simulator import (
    SimulationResult,
    simulate,
)


@dataclass(frozen=True, slots=True)
class IndependentSplit:
    train: SimulationResult
    validation: SimulationResult
    test: SimulationResult


def namespace_dataset(result, namespace):
    def scoped(value):
        return f"{namespace}:{value}"

    fields = (
        "event_id",
        "citizen_id",
        "device_id",
        "institution_id",
        "issuer_id",
        "credential_id",
        "session_id",
        "consent_id",
        "resource_id",
    )

    events = tuple(
        replace(
            event,
            **{
                field: scoped(getattr(event, field))
                for field in fields
            },
        )
        for event in result.events
    )

    labels = tuple(
        replace(
            label,
            event_id=scoped(label.event_id),
            campaign_id=(
                scoped(label.campaign_id)
                if label.campaign_id is not None
                else None
            ),
        )
        for label in result.labels
    )

    return validate_dataset(
        SimulationResult(events, labels)
    )


def independent_split(
    config=None,
    seeds=(17, 43, 71),
):
    if config is None:
        config = SimulationConfig()

    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Three distinct seeds required")

    partitions = []

    for seed in seeds:
        result = simulate(
            replace(config, seed=seed)
        )

        partitions.append(
            namespace_dataset(
                result, f"population-{seed}"
            )
        )

    return IndependentSplit(*partitions)
