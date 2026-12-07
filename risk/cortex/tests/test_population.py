from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.population import create_population


def test_population_size():
    population = create_population(SimulationConfig())

    assert len(population.citizens) == 48
    assert len(population.institutions) == 6
    assert len(population.issuers) == 2
    assert len(population.devices) == 56


def test_unique_credentials():
    population = create_population(SimulationConfig())

    credentials = {
        citizen.credential_id
        for citizen in population.citizens
    }

    assert len(credentials) == 48


def test_legitimate_shared_devices():
    population = create_population(SimulationConfig())

    first = population.citizens[0]
    second = population.citizens[1]

    assert first.personal_device != second.personal_device
    assert first.shared_device == second.shared_device


def test_population_reproducibility():
    config = SimulationConfig(seed=17)

    assert create_population(config) == create_population(config)
