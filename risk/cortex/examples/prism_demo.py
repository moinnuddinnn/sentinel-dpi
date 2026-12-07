"""Generate explanations from a trained SENTINEL checkpoint."""

import argparse
import json

from pathlib import Path

import torch

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.simulator import simulate
from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.temporal import prepare_stream

from risk.cortex.inference.multitask import (
    load_multitask_checkpoint,
    assess_event,
)

from risk.cortex.explainability.prism import explain_event
from risk.cortex.explainability.history import explain_history


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default=(
            "experiments/multitask/"
            "independent-107/full_multitask.pt"
        ),
    )

    parser.add_argument("--seed", type=int, default=307)
    parser.add_argument("--target", type=int, default=30)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--history-candidates", type=int, default=3)

    parser.add_argument(
        "--output",
        default="experiments/prism/explanation.json",
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    model, checkpoint = load_multitask_checkpoint(
        args.checkpoint
    )

    result = simulate(
        SimulationConfig(seed=args.seed)
    )

    if not 0 <= args.target < len(result.events):
        raise ValueError("Target outside simulation")

    stream = prepare_stream(
        DPIGraphDataset(
            result,
            target_indices=range(args.target + 1),
            history_window=checkpoint["history_window"],
        )
    )

    memory = {}

    # Process earlier observations normally.
    for frame in stream.frames[:-1]:
        assess_event(
            model, checkpoint, frame, memory
        )

    # Explain before updating memory for the target.
    frame = stream.frames[-1]

    explanation = explain_event(
        model,
        checkpoint,
        frame,
        memory,
        integration_steps=args.steps,
    )

    explanation["explanations"]["history"] = explain_history(
        model,
        result.events[:args.target + 1],
        history_window=checkpoint["history_window"],
        max_candidates=args.history_candidates,
    )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        json.dumps(
            explanation,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("=" * 60)
    print("SENTINEL PRISM")
    print("=" * 60)

    print("\nPREDICTION")

    print(json.dumps(
        explanation["prediction"],
        indent=2,
    ))

    print("\nTOP FEATURE ATTRIBUTIONS")

    for row in explanation["explanations"][
        "features"
    ]["feature_importance"][:3]:
        print(row)

    print("\nTOP RELATIONSHIP ATTRIBUTIONS")

    for row in explanation["explanations"][
        "relationships"
    ]["relations"][:3]:
        print(row)

    print("\nTEMPORAL ATTRIBUTION")

    for row in explanation["explanations"][
        "history"
    ]["observations"]:
        print(row)

    print("\nFIDELITY")

    print(json.dumps(
        explanation["explanations"]["fidelity"],
        indent=2,
    ))

    print("\nExplanation saved to:", output)
    print("PRISM EXPLANATION COMPLETE")


if __name__ == "__main__":
    main()
