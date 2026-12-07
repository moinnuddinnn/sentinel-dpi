import json

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.export import export_dataset


def test_dataset_files(tmp_path):
    metadata = export_dataset(
        SimulationConfig(), tmp_path
    )

    assert (tmp_path / "events.jsonl").exists()
    assert (tmp_path / "labels.jsonl").exists()
    assert (tmp_path / "metadata.json").exists()

    assert metadata["events"] == 240
    assert metadata["malicious_events"] == 36
    assert metadata["synthetic"] is True


def test_separate_ground_truth(tmp_path):
    export_dataset(SimulationConfig(), tmp_path)

    events = [
        json.loads(line)
        for line in (
            tmp_path / "events.jsonl"
        ).read_text().splitlines()
    ]

    labels = [
        json.loads(line)
        for line in (
            tmp_path / "labels.jsonl"
        ).read_text().splitlines()
    ]

    assert len(events) == len(labels) == 240

    for event, label in zip(events, labels):
        assert event["event_id"] == label["event_id"]
        assert "threat_type" not in event
        assert "threat_type" in label
