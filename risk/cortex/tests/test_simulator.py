from collections import Counter
from dataclasses import asdict

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.labels import ThreatType
from risk.cortex.data.simulator import simulate
from risk.cortex.graph.builder import build_snapshot


def test_simulation_size():
    result = simulate()

    assert len(result.events) == 240
    assert len(result.labels) == 240


def test_exact_attack_prevalence():
    result = simulate()

    assert sum(
        label.binary_label
        for label in result.labels
    ) == 36


def test_chronological_order():
    events = simulate().events

    assert all(
        first.timestamp_ms < second.timestamp_ms
        for first, second in zip(events, events[1:])
    )


def test_label_alignment():
    result = simulate()

    assert all(
        event.event_id == label.event_id
        for event, label in zip(
            result.events, result.labels
        )
    )

    assert len({
        event.event_id for event in result.events
    }) == 240


def test_campaign_sizes():
    result = simulate()

    campaigns = Counter(
        label.campaign_id
        for label in result.labels
        if label.malicious
    )

    assert len(campaigns) == 12
    assert set(campaigns.values()) == {3}


def test_all_threat_types():
    result = simulate()

    observed = {
        label.threat_type
        for label in result.labels
    }

    assert observed == set(ThreatType)


def test_reproducibility():
    first = simulate(SimulationConfig(seed=42))
    second = simulate(SimulationConfig(seed=42))
    third = simulate(SimulationConfig(seed=43))

    assert first == second
    assert first != third


def test_zero_attack_simulation():
    result = simulate(
        SimulationConfig(attack_campaigns=0)
    )

    assert all(
        not label.malicious
        for label in result.labels
    )


def test_labels_not_exposed_in_events():
    result = simulate()

    for event in result.events:
        fields = asdict(event)

        assert "threat_type" not in fields
        assert "campaign_id" not in fields
        assert "malicious" not in fields


def test_graph_builder_compatibility():
    result = simulate()

    snapshot = build_snapshot(
        result.events,
        result.events[19].event_id,
    )

    assert snapshot.target_index == 19
    assert snapshot.graph["request"].num_nodes == 20
    assert snapshot.graph.validate()
