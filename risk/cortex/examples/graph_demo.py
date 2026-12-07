"""Demonstrate event-driven SENTINEL CORTEX inference."""

import torch

from risk.cortex.data.events import DPIEvent
from risk.cortex.graph.builder import build_snapshot
from risk.cortex.models.hgt import SentinelHGT
from risk.cortex.inference.snapshot import predict_snapshot


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    events = []

    for i in range(10):
        events.append(
            DPIEvent(
                event_id=f"request-{i}",
                timestamp_ms=1000 + i * 1000,
                citizen_id=f"citizen-{i}",
                device_id=f"device-{i % 3}",
                institution_id=f"institution-{i % 2}",
                issuer_id="issuer-001",
                credential_id=f"credential-{i}",
                session_id=f"session-{i}",
                consent_id=f"consent-{i}",
                resource_id="benefit-resource",
                amount_minor=1500 + i * 100,
                failed_attempts=i % 3,
                mfa_verified=(i % 4 != 0),
            )
        )

    snapshot = build_snapshot(events, "request-9")

    model = SentinelHGT()
    model.eval()

    print("=" * 60)
    print("SENTINEL CORTEX - GRAPH INTELLIGENCE")
    print("=" * 60)

    print("Total events:", len(events))
    print("Graph nodes:", snapshot.graph.num_nodes)
    print("Graph edges:", snapshot.graph.num_edges)
    print("Cutoff:", snapshot.cutoff_ms)

    print("\nNODE DISTRIBUTION")

    for node_type in snapshot.graph.node_types:
        print(
            f"{node_type:15}",
            snapshot.graph[node_type].num_nodes,
        )

    probability = predict_snapshot(model, snapshot)

    print("\nTarget request: request-9")
    print(f"Illustrative risk score: {probability:.4f}")
    print("WARNING: Model is untrained.")
    print("GRAPH INFERENCE COMPLETE")


if __name__ == "__main__":
    main()
