import pytest

from risk.cortex.runtime.engine import ShadowEngine
from risk.cortex.runtime.journal import JournaledEngine

from risk.cortex.tests.test_shadow_runtime import (
    engine,
    observation,
    DIGEST,
)


def ordered_event(index):
    request = observation(index)

    request.sequence = index + 1
    request.model_sha256 = DIGEST

    return request


def fresh_engine(original):
    return ShadowEngine(
        original.model,
        original.checkpoint,
        original.digest,
        reset_after=original.reset_after,
    )


def test_durable_duplicate(tmp_path):
    runtime = JournaledEngine(
        engine(),
        tmp_path / "journal.db",
    )

    try:
        first = runtime.observe(ordered_event(0))
        second = runtime.observe(ordered_event(0))

        assert first == second
        assert first.sequence == 1
        assert runtime.count == 1

    finally:
        runtime.close()


def test_restart_recovery(tmp_path):
    original = engine()
    path = tmp_path / "journal.db"

    first = JournaledEngine(original, path)

    saved = first.observe(ordered_event(0))

    first.observe(ordered_event(1))

    first.close()

    restored = JournaledEngine(
        fresh_engine(original),
        path,
    )

    try:
        assert restored.count == 2
        assert restored.last_sequence == 2
        assert restored.engine.observations == 2

        assert restored.observe(
            ordered_event(0)
        ) == saved

        response = restored.observe(
            ordered_event(2)
        )

        assert response.observations == 3
        assert response.sequence == 3

    finally:
        restored.close()


def test_conflicting_replay(tmp_path):
    runtime = JournaledEngine(
        engine(),
        tmp_path / "journal.db",
    )

    try:
        runtime.observe(ordered_event(0))

        changed = ordered_event(0)
        changed.amount_minor = 999

        with pytest.raises(ValueError):
            runtime.observe(changed)

        assert runtime.count == 1

    finally:
        runtime.close()


def test_model_isolation(tmp_path):
    runtime = JournaledEngine(
        engine(),
        tmp_path / "journal.db",
    )

    try:
        request = ordered_event(0)
        request.model_sha256 = "0" * 64

        with pytest.raises(ValueError):
            runtime.observe(request)

        assert runtime.count == 0

    finally:
        runtime.close()


def test_memory_epoch_recovery(tmp_path):
    original = engine(reset_after=2)

    path = tmp_path / "journal.db"

    runtime = JournaledEngine(original, path)

    for index in range(5):
        runtime.observe(ordered_event(index))

    runtime.close()

    restored = JournaledEngine(
        fresh_engine(original),
        path,
    )

    try:
        assert restored.engine.memory_epoch == 2
        assert restored.engine.observations == 1

        response = restored.observe(
            ordered_event(5)
        )

        assert response.memory_epoch == 2
        assert response.observations == 2

    finally:
        restored.close()


def test_recovery_prediction_consistency(tmp_path):
    original = engine()

    path = tmp_path / "journal.db"

    runtime = JournaledEngine(original, path)

    for index in range(3):
        runtime.observe(ordered_event(index))

    runtime.close()

    expected = original.observe(
        ordered_event(3)
    )

    restored = JournaledEngine(
        fresh_engine(original),
        path,
    )

    try:
        actual = restored.observe(
            ordered_event(3)
        )

        assert actual.risk_probability == pytest.approx(
            expected.risk_probability,
            abs=1e-6,
        )

        assert actual.observations == expected.observations

    finally:
        restored.close()
