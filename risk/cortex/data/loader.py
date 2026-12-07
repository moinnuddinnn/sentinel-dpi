"""Load and validate exported synthetic DPI datasets."""

import json

from collections import Counter
from pathlib import Path

from risk.cortex.data.events import DPIEvent
from risk.cortex.data.labels import ThreatLabel, ThreatType
from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.simulator import SimulationResult


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def validate_dataset(result):
    events = result.events
    labels = result.labels

    if not events:
        raise ValueError("Dataset is empty")

    if len(events) != len(labels):
        raise ValueError("Event and label counts differ")

    seen = set()
    campaigns = {}

    for event, label in zip(events, labels):
        if event.event_id != label.event_id:
            raise ValueError("Event-label alignment failed")

        if event.event_id in seen:
            raise ValueError("Duplicate event identifier")

        seen.add(event.event_id)

        if label.malicious:
            previous = campaigns.setdefault(
                label.campaign_id,
                label.threat_type,
            )

            if previous != label.threat_type:
                raise ValueError("Inconsistent campaign type")

    for first, second in zip(events, events[1:]):
        if first.timestamp_ms > second.timestamp_ms:
            raise ValueError("Events are not chronological")

    return result


def load_dataset(directory):
    directory = Path(directory)

    metadata = json.loads(
        (directory / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported dataset schema")

    if metadata.get("synthetic") is not True:
        raise ValueError("Only synthetic datasets are supported")

    config = SimulationConfig(
        **metadata["configuration"]
    )

    events = tuple(
        DPIEvent(**row)
        for row in read_jsonl(directory / "events.jsonl")
    )

    labels = tuple(
        ThreatLabel(
            event_id=row["event_id"],
            threat_type=ThreatType(row["threat_type"]),
            campaign_id=row["campaign_id"],
        )
        for row in read_jsonl(directory / "labels.jsonl")
    )

    result = validate_dataset(
        SimulationResult(events, labels)
    )

    malicious = sum(label.binary_label for label in labels)

    counts = dict(Counter(
        label.threat_type.value for label in labels
    ))

    if metadata["events"] != len(events):
        raise ValueError("Incorrect metadata event count")

    if config.event_count != len(events):
        raise ValueError("Incorrect configured event count")

    if metadata["malicious_events"] != malicious:
        raise ValueError("Incorrect malicious event count")

    if config.malicious_event_count != malicious:
        raise ValueError("Incorrect configured attack count")

    if metadata["class_distribution"] != counts:
        raise ValueError("Incorrect class distribution")

    return result
