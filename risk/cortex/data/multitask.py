"""Supervision for chronological multi-task learning."""

from dataclasses import dataclass

from risk.cortex.data.temporal import (
    TemporalStream,
    prepare_stream,
)
from risk.cortex.data.dataset import THREAT_CLASSES


@dataclass
class MultiTaskStream:
    temporal: TemporalStream
    threat_classes: tuple[int, ...]


def prepare_multitask_stream(dataset):
    temporal = prepare_stream(dataset)

    classes = tuple(
        THREAT_CLASSES[
            dataset.result.labels[index].threat_type
        ]
        for index in temporal.targets
    )

    if len(classes) != len(temporal.labels):
        raise ValueError("Supervision alignment failed")

    if any(
        binary != int(category != 0)
        for binary, category in zip(
            temporal.labels, classes
        )
    ):
        raise ValueError("Inconsistent threat supervision")

    return MultiTaskStream(
        temporal=temporal,
        threat_classes=classes,
    )
