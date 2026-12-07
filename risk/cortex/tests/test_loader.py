import json

from dataclasses import replace

import pytest

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.export import export_dataset
from risk.cortex.data.loader import (
    load_dataset,
    validate_dataset,
)
from risk.cortex.data.simulator import simulate


def test_dataset_roundtrip(tmp_path):
    config = SimulationConfig()

    export_dataset(config, tmp_path)

    assert load_dataset(tmp_path) == simulate(config)


def test_duplicate_events():
    result = simulate()

    modified = replace(
        result,
        events=(result.events[0],) + result.events,
        labels=(result.labels[0],) + result.labels,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        validate_dataset(modified)


def test_label_count_mismatch():
    result = simulate()

    with pytest.raises(ValueError):
        validate_dataset(
            replace(result, labels=result.labels[:-1])
        )


def test_label_alignment():
    result = simulate()

    with pytest.raises(ValueError, match="alignment"):
        validate_dataset(
            replace(result, labels=result.labels[::-1])
        )


def test_chronological_validation():
    result = simulate()

    with pytest.raises(ValueError, match="chronological"):
        validate_dataset(
            replace(
                result,
                events=result.events[::-1],
                labels=result.labels[::-1],
            )
        )


def test_metadata_corruption(tmp_path):
    export_dataset(SimulationConfig(), tmp_path)

    path = tmp_path / "metadata.json"

    metadata = json.loads(path.read_text())
    metadata["events"] = 999

    path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="metadata"):
        load_dataset(tmp_path)
