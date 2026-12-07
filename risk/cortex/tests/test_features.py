import math
from dataclasses import replace

import pytest

from risk.cortex.graph.features import (
    encode_features,
    FEATURE_NAMES,
)
from risk.cortex.tests.test_events import event


def test_feature_dimensions():
    features = encode_features([event()], 1000, 2, 2)

    assert len(features) == len(FEATURE_NAMES) == 8


def test_observation_count():
    features = encode_features(
        [event(), event()], 1000, 2, 2
    )

    assert features[0] == math.log1p(2)


def test_mfa_rate():
    events = [
        event(),
        replace(event(), mfa_verified=False),
    ]

    features = encode_features(events, 1000, 2, 2)

    assert features[4] == 0.5


def test_recency():
    features = encode_features([event()], 2000, 2, 2)

    assert features[2] == math.log1p(1)


def test_empty_history():
    assert encode_features([], 0, 0, 0) == [0.0] * 8


def test_future_event_rejected():
    with pytest.raises(ValueError):
        encode_features([event()], 999, 2, 2)
