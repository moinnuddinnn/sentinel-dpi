"""Campaign-aware chronological dataset partitioning."""

from dataclasses import dataclass

from risk.cortex.data.loader import validate_dataset


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]


def valid_boundaries(labels):
    intervals = {}

    for index, label in enumerate(labels):
        if label.campaign_id is None:
            continue

        campaign = label.campaign_id

        if campaign not in intervals:
            intervals[campaign] = [index, index]
        else:
            intervals[campaign][1] = index

    return [
        boundary
        for boundary in range(1, len(labels))
        if not any(
            first < boundary <= last
            for first, last in intervals.values()
        )
    ]


def temporal_split(
    result,
    train_fraction=0.60,
    validation_fraction=0.20,
    require_both_classes=True,
):
    validate_dataset(result)

    if not (
        0 < train_fraction < 1
        and 0 < validation_fraction < 1
        and train_fraction + validation_fraction < 1
    ):
        raise ValueError("Invalid partition fractions")

    labels = result.labels
    n = len(labels)

    target_first = n * train_fraction
    target_second = n * (
        train_fraction + validation_fraction
    )

    boundaries = valid_boundaries(labels)

    positive_prefix = [0]

    for label in labels:
        positive_prefix.append(
            positive_prefix[-1] + label.binary_label
        )

    def has_both_classes(start, end):
        positives = (
            positive_prefix[end]
            - positive_prefix[start]
        )

        return 0 < positives < end - start

    candidates = []

    for first in boundaries:
        for second in boundaries:
            if first >= second:
                continue

            if require_both_classes and not all((
                has_both_classes(0, first),
                has_both_classes(first, second),
                has_both_classes(second, n),
            )):
                continue

            distance = (
                abs(first - target_first)
                + abs(second - target_second)
            )

            candidates.append(
                (distance, first, second)
            )

    if not candidates:
        raise ValueError(
            "No feasible campaign-safe temporal split"
        )

    _, first, second = min(candidates)

    return TemporalSplit(
        train=tuple(range(0, first)),
        validation=tuple(range(first, second)),
        test=tuple(range(second, n)),
    )
