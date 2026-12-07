"""Historical, label-free node feature construction."""

import math

FEATURE_NAMES = (
    "log_observation_count",
    "log_observed_lifetime_seconds",
    "log_recency_seconds",
    "mean_failed_attempts",
    "mfa_verification_rate",
    "log_mean_amount_minor",
    "log_unique_neighbors",
    "log_relation_diversity",
)


def encode_features(
    events,
    cutoff_ms,
    neighbor_count,
    relation_count,
):
    if not events:
        return [0.0] * len(FEATURE_NAMES)

    if any(e.timestamp_ms > cutoff_ms for e in events):
        raise ValueError("Future event in feature history")

    if neighbor_count < 0 or relation_count < 0:
        raise ValueError("Negative graph count")

    count = len(events)

    first = min(e.timestamp_ms for e in events)
    last = max(e.timestamp_ms for e in events)

    lifetime = (last - first) / 1000.0
    recency = (cutoff_ms - last) / 1000.0

    mean_failures = sum(
        e.failed_attempts for e in events
    ) / count

    mfa_rate = sum(
        e.mfa_verified for e in events
    ) / count

    mean_amount = sum(
        e.amount_minor for e in events
    ) / count

    return [
        math.log1p(count),
        math.log1p(lifetime),
        math.log1p(recency),
        mean_failures,
        mfa_rate,
        math.log1p(mean_amount),
        math.log1p(neighbor_count),
        math.log1p(relation_count),
    ]
