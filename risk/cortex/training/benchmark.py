"""Reproducible SENTINEL neural architecture benchmarks."""

import argparse
import json

from pathlib import Path
from dataclasses import asdict

import torch

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.simulator import simulate
from risk.cortex.data.splits import temporal_split
from risk.cortex.data.independent import independent_split
from risk.cortex.data.dataset import DPIGraphDataset

from risk.cortex.models.factory import (
    create_model,
    MODEL_NAMES,
)

from risk.cortex.training.trainer import (
    fit,
    make_loader,
    collect_predictions,
)

from risk.cortex.evaluation.calibration import (
    fit_calibration,
    calibrate,
    review_threshold,
)

from risk.cortex.evaluation.metrics import evaluate_predictions


def create_partitions(config, protocol, history_window):
    if protocol == "temporal":
        result = simulate(config)

        split = temporal_split(result)

        return tuple(
            DPIGraphDataset(
                result,
                indices,
                history_window=history_window,
            )
            for indices in (
                split.train,
                split.validation,
                split.test,
            )
        )

    if protocol == "independent":
        split = independent_split(
            config,
            seeds=(
                config.seed,
                config.seed + 1,
                config.seed + 2,
            ),
        )

        return tuple(
            DPIGraphDataset(
                result,
                history_window=history_window,
            )
            for result in (
                split.train,
                split.validation,
                split.test,
            )
        )

    raise ValueError("Unknown evaluation protocol")


def run_benchmark(args):
    torch.set_num_threads(args.threads)

    config = SimulationConfig(
        seed=args.seed,
        event_count=args.events,
        attack_campaigns=args.campaigns,
    )

    training, validation, testing = create_partitions(
        config,
        args.protocol,
        args.history_window,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print("Preparing causal graph snapshots...", flush=True)

    training_labels = training.binary_labels()

    # Cache this small experiment's graphs in memory.
    # This avoids rebuilding every snapshot in every epoch.
    training = list(training)
    validation = list(validation)
    testing = list(testing)

    print("Training samples:", len(training))
    print("Validation samples:", len(validation))
    print("Test samples:", len(testing))

    report = {
        "simulation": asdict(config),
        "protocol": args.protocol,
        "training_configuration": vars(args),
        "partitions": {
            "train": len(training),
            "validation": len(validation),
            "test": len(testing),
        },
        "models": {},
    }

    models = (
        MODEL_NAMES
        if args.model == "all"
        else (args.model,)
    )

    for name in models:
        print("\n" + "=" * 60)
        print("TRAINING:", name.upper())
        print("=" * 60)

        torch.manual_seed(args.seed)

        model = create_model(
            name,
            hidden_dim=args.hidden_dim,
        )

        training_result = fit(
            model,
            training,
            validation,
            training_labels,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )

        validation_logits, validation_labels = collect_predictions(
            model,
            make_loader(validation, args.batch_size),
        )

        calibration = fit_calibration(
            validation_logits,
            validation_labels,
        )

        validation_probabilities = calibrate(
            validation_logits,
            calibration,
        )

        threshold = review_threshold(
            validation_probabilities,
            args.review_budget,
        )

        validation_metrics = evaluate_predictions(
            validation_labels,
            validation_probabilities,
            threshold,
        )

        test_logits, test_labels = collect_predictions(
            model,
            make_loader(testing, args.batch_size),
        )

        test_probabilities = calibrate(
            test_logits,
            calibration,
        )

        test_metrics = evaluate_predictions(
            test_labels,
            test_probabilities,
            threshold,
        )

        parameters = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        checkpoint = {
            "model_name": name,
            "hidden_dim": args.hidden_dim,
            "history_window": args.history_window,
            "state_dict": model.state_dict(),
            "calibration": calibration,
            "review_threshold": threshold,
        }

        torch.save(
            checkpoint,
            output / f"{name}.pt",
        )

        report["models"][name] = {
            "parameters": parameters,
            "training": training_result,
            "calibration": calibration,
            "review_threshold": threshold,
            "validation": validation_metrics,
            "test": test_metrics,
        }

        print("\nHELD-OUT TEST RESULTS")

        for key, value in test_metrics.items():
            if isinstance(value, float):
                print(f"{key:24} {value:.5f}")

        # Preserve completed model results after each experiment.
        temporary = output / "report.tmp"

        temporary.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ) + "\n"
        )

        temporary.replace(output / "report.json")

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=(*MODEL_NAMES, "all"),
        default="all",
    )

    parser.add_argument(
        "--protocol",
        choices=("temporal", "independent"),
        default="temporal",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--events", type=int, default=240)
    parser.add_argument("--campaigns", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--history-window", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--review-budget",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--output",
        default="experiments/cortex/benchmark",
    )

    args = parser.parse_args()

    run_benchmark(args)

    print("\nBENCHMARK COMPLETE")
    print("Results saved to:", args.output)


if __name__ == "__main__":
    main()
