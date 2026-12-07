"""Export synthetic DPI research datasets."""

import argparse
import json

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.simulator import simulate


def export_dataset(config, output_directory):
    result = simulate(config)

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)

    with (output / "events.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for event in result.events:
            handle.write(
                json.dumps(asdict(event), sort_keys=True) + "\n"
            )

    with (output / "labels.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for label in result.labels:
            handle.write(
                json.dumps(asdict(label), sort_keys=True) + "\n"
            )

    counts = Counter(
        label.threat_type.value
        for label in result.labels
    )

    metadata = {
        "schema_version": 1,
        "synthetic": True,
        "configuration": asdict(config),
        "events": len(result.events),
        "malicious_events": sum(
            label.binary_label
            for label in result.labels
        ),
        "attack_prevalence": config.attack_prevalence,
        "class_distribution": dict(counts),
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic SENTINEL datasets"
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--citizens", type=int, default=48)
    parser.add_argument("--institutions", type=int, default=6)
    parser.add_argument("--events", type=int, default=240)
    parser.add_argument("--campaigns", type=int, default=12)
    parser.add_argument(
        "--output",
        default="experiments/adversary",
    )

    args = parser.parse_args()

    config = SimulationConfig(
        seed=args.seed,
        citizen_count=args.citizens,
        institution_count=args.institutions,
        event_count=args.events,
        attack_campaigns=args.campaigns,
    )

    metadata = export_dataset(config, args.output)

    print("SENTINEL ADVERSARY")
    print(json.dumps(metadata, indent=2))
    print("Dataset exported to:", args.output)


if __name__ == "__main__":
    main()
