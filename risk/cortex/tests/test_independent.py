import pytest

from risk.cortex.data.independent import independent_split


def test_population_sizes():
    split = independent_split()

    assert len(split.train.events) == 240
    assert len(split.validation.events) == 240
    assert len(split.test.events) == 240


def test_independent_entity_identifiers():
    split = independent_split()

    fields = (
        "citizen_id",
        "device_id",
        "institution_id",
        "credential_id",
    )

    for field in fields:
        train = {
            getattr(e, field)
            for e in split.train.events
        }

        validation = {
            getattr(e, field)
            for e in split.validation.events
        }

        test = {
            getattr(e, field)
            for e in split.test.events
        }

        assert not train & validation
        assert not train & test
        assert not validation & test


def test_label_alignment():
    split = independent_split()

    for dataset in (
        split.train, split.validation, split.test
    ):
        assert all(
            e.event_id == label.event_id
            for e, label in zip(
                dataset.events, dataset.labels
            )
        )


def test_reproducible_populations():
    assert independent_split() == independent_split()


def test_duplicate_seeds_rejected():
    with pytest.raises(ValueError):
        independent_split(seeds=(17, 17, 43))
