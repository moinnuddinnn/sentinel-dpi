import math

import pytest
import torch

from risk.cortex.data.simulator import simulate

from risk.cortex.explainability.history import (
    replay_logit,
    explain_history,
)

from risk.cortex.tests.test_prism_context import prism_fixture


def test_replay_matches_chronos():
    model, stream = prism_fixture()

    events = simulate().events[:4]

    memory = {}

    with torch.no_grad():
        for frame in stream.frames:
            logit = model.step(frame, memory)

    replayed = replay_logit(
        model, events, history_window=4
    )

    assert replayed == pytest.approx(
        logit.item(), abs=1e-6
    )


def test_historical_counterfactuals():
    model, _ = prism_fixture()

    events = simulate().events[:5]

    result = explain_history(
        model,
        events,
        history_window=4,
        max_candidates=2,
    )

    assert result["evaluated_candidates"] == 2

    assert result["target_event_id"] == events[-1].event_id

    assert all(
        row["historical_position"] < 4
        and math.isfinite(row["signed_influence"])
        for row in result["observations"]
    )


def test_no_historical_observations():
    model, _ = prism_fixture()

    result = explain_history(
        model,
        simulate().events[:1],
    )

    assert result["observations"] == []


def test_invalid_chronology():
    model, _ = prism_fixture()

    events = simulate().events[:4][::-1]

    with pytest.raises(ValueError):
        replay_logit(model, events)
