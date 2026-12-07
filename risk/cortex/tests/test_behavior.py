from random import Random

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.population import create_population
from risk.cortex.data.behavior import (
    choose_device,
    choose_institution,
    create_observation,
)


def test_normal_device_choices():
    population = create_population(SimulationConfig())
    citizen = population.citizens[0]
    rng = Random(42)

    choices = {
        choose_device(rng, citizen)
        for _ in range(100)
    }

    assert choices == {
        citizen.personal_device,
        citizen.shared_device,
    }


def test_normal_institution_choices():
    population = create_population(SimulationConfig())
    citizen = population.citizens[0]

    result = choose_institution(
        Random(42), citizen, population
    )

    assert result in population.institutions


def test_observation_is_reproducible():
    population = create_population(SimulationConfig())
    citizen = population.citizens[0]

    args = (
        1,
        1000,
        citizen,
        citizen.personal_device,
        population.institutions[0],
    )

    assert (
        create_observation(Random(42), *args)
        == create_observation(Random(42), *args)
    )


def test_observable_features_are_valid():
    population = create_population(SimulationConfig())
    citizen = population.citizens[0]

    event = create_observation(
        Random(42),
        1,
        1000,
        citizen,
        citizen.personal_device,
        population.institutions[0],
    )

    assert event.amount_minor >= 100
    assert event.failed_attempts >= 0
    assert event.credential_id == citizen.credential_id
