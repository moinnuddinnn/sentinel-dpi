"""Controlled experiments for CHRONOS recurrent memory."""

import argparse
import json

from pathlib import Path
from dataclasses import asdict

import torch

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.temporal import prepare_stream
from risk.cortex.models.chronos import ChronosHGT

from risk.cortex.training.benchmark import (
    create_partitions,
)

from risk.cortex.training.temporal_trainer import (
    fit_temporal,
    collect_temporal_predictions,
)

from risk.cortex.evaluation.calibration import (
    fit_calibration,
    calibrate,
    review_threshold,
)

from risk.cortex.evaluation.metrics import (
    evaluate_predictions,
)


def run_benchmark(args):
    torch.set_num_threads(args.threads)

    config = SimulationConfig(
        seed=args.seed,
        event_count=args.events,
        attack_campaigns=args.campaigns,
    )

    datasets = create_partitions(
        config,
        args.protocol,
        args.history_window,
    )

    print("Preparing chronological graph streams...")

    training, validation, testing = (
        prepare_stream(dataset)
        for dataset in datasets
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    report = {
        "simulation": asdict(config),
        "protocol": args.protocol,
        "training_configuration": vars(args),
        "partitions": {
            "train": len(training.targets),
            "validation": len(validation.targets),
            "test": len(testing.targets),
        },
        "models": {},
    }

    for name, use_memory in (
        ("chronos_reset", False),
        ("chronos_memory", True),
    ):
        print("\n" + "=" * 60)
        print("TRAINING:", name.upper())
        print("=" * 60)

        torch.manual_seed(args.seed)

        model = ChronosHGT(
            hidden_dim=args.hidden_dim
        )

        history = fit_temporal(
            model,
            training,
            validation,
            epochs=args.epochs,
            patience=args.patience,
            chunk_size=args.chunk_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            use_memory=use_memory,
        )

        validation_logits, validation_labels = (
            collect_temporal_predictions(
                model,
                validation,
                use_memory=use_memory,
            )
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

        test_logits, test_labels = (
            collect_temporal_predictions(
                model,
                testing,
                use_memory=use_memory,
            )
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

        torch.save({
            "model_name": name,
            "hidden_dim": args.hidden_dim,
            "history_window": args.history_window,
            "use_memory": use_memory,
            "state_dict": model.state_dict(),
            "calibration": calibration,
            "review_threshold": threshold,
        }, output / f"{name}.pt")

        report["models"][name] = {
            "use_memory": use_memory,
            "parameters": sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            ),
            "training": history,
            "calibration": calibration,
            "review_threshold": threshold,
            "validation": validation_metrics,
            "test": test_metrics,
        }

        print("\nHELD-OUT TEST RESULTS")

        for key, value in test_metrics.items():
            if isinstance(value, float):
                print(f"{key:24} {value:.5f}")

        temporary = output / "report.tmp"

        temporary.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ) + "\n"
        )

        temporary.replace(output / "report.json")

    memory_ap = report["models"][
        "chronos_memory"
    ]["test"]["average_precision"]

    reset_ap = report["models"][
        "chronos_reset"
    ]["test"]["average_precision"]

    report["memory_ap_difference"] = (
        memory_ap - reset_ap
    )

    (output / "report.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("\nTEMPORAL MEMORY ABLATION")

    print(f"Reset AP:      {reset_ap:.5f}")
    print(f"Memory AP:     {memory_ap:.5f}")
    print(f"AP difference: {memory_ap - reset_ap:+.5f}")

    print("\nCHRONOS BENCHMARK COMPLETE")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocol",
        choices=("temporal", "independent"),
        default="temporal",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--events", type=int, default=240)
    parser.add_argument("--campaigns", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--history-window", type=int, default=32)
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
        default="experiments/chronos/benchmark",
    )

    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
