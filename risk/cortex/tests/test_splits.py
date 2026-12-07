import pytest

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.simulator import simulate
from risk.cortex.data.splits import temporal_split


def test_complete_partition():
    result = simulate()
    split = temporal_split(result)

    combined = (
        split.train + split.validation + split.test
    )

    assert combined == tuple(range(len(result.events)))


def test_temporal_order():
    split = temporal_split(simulate())

    assert max(split.train) < min(split.validation)
    assert max(split.validation) < min(split.test)


def test_partition_disjointness():
    split = temporal_split(simulate())

    train = set(split.train)
    validation = set(split.validation)
    test = set(split.test)

    assert not train & validation
    assert not train & test
    assert not validation & test


def test_campaign_isolation():
    result = simulate()
    split = temporal_split(result)

    def campaigns(indices):
        return {
            result.labels[i].campaign_id
            for i in indices
            if result.labels[i].campaign_id is not None
        }

    train = campaigns(split.train)
    validation = campaigns(split.validation)
    test = campaigns(split.test)

    assert not train & validation
    assert not train & test
    assert not validation & test


def test_both_classes_present():
    result = simulate()
    split = temporal_split(result)

    for indices in (
        split.train,
        split.validation,
        split.test,
    ):
        assert {
            result.labels[i].binary_label
            for i in indices
        } == {0, 1}


def test_split_reproducibility():
    result = simulate()

    assert temporal_split(result) == temporal_split(result)


def test_invalid_fraction():
    with pytest.raises(ValueError):
        temporal_split(simulate(), 0.9, 0.5)


def test_impossible_class_distribution():
    result = simulate(
        SimulationConfig(attack_campaigns=0)
    )

    with pytest.raises(ValueError, match="feasible"):
        temporal_split(result)
