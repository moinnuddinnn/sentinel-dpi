"""Controlled multi-objective neural architecture experiments."""

import argparse
import json

from pathlib import Path
from dataclasses import asdict

import torch

from risk.cortex.data.config import SimulationConfig
from risk.cortex.data.multitask import prepare_multitask_stream
from risk.cortex.models.multitask import MultiTaskChronos

from risk.cortex.training.benchmark import create_partitions

from risk.cortex.training.multitask_trainer import (
    fit_multitask,
    collect_predictions,
)

from risk.cortex.evaluation.calibration import (
    fit_calibration,
    calibrate,
    review_threshold,
)

from risk.cortex.evaluation.metrics import evaluate_predictions

from risk.cortex.evaluation.multitask import (
    predictive_entropy,
    evaluate_auxiliary,
)


EXPERIMENTS = (
    ("binary_only", 0.0, 0.0),
    ("risk_classification", 0.5, 0.0),
    ("full_multitask", 0.5, 0.2),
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

    training, validation, testing = (
        prepare_multitask_stream(dataset)
        for dataset in datasets
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    report = {
        "simulation": asdict(config),
        "protocol": args.protocol,
        "training_configuration": vars(args),
        "models": {},
    }

    for name, class_weight, link_weight in EXPERIMENTS:

        print("\n" + "=" * 60)
        print("TRAINING:", name.upper())
        print("=" * 60)

        torch.manual_seed(args.seed)

        model = MultiTaskChronos(
            hidden_dim=args.hidden_dim
        )

        history = fit_multitask(
            model,
            training,
            validation,
            epochs=args.epochs,
            patience=args.patience,
            chunk_size=args.chunk_size,
            class_weight=class_weight,
            link_weight=link_weight,
            seed=args.seed,
        )

        val = collect_predictions(model, validation)

        calibration = fit_calibration(
            val["risk_logits"],
            val["binary_labels"],
        )

        val_probabilities = calibrate(
            val["risk_logits"],
            calibration,
        )

        threshold = review_threshold(
            val_probabilities,
            args.review_budget,
        )

        uncertainty_threshold = review_threshold(
            predictive_entropy(val_probabilities),
            args.review_budget,
        )

        test = collect_predictions(model, testing)

        test_probabilities = calibrate(
            test["risk_logits"],
            calibration,
        )

        entropy = predictive_entropy(
            test_probabilities
        )

        test_metrics = evaluate_predictions(
            test["binary_labels"],
            test_probabilities,
            threshold,
        )

        auxiliary = evaluate_auxiliary(test)

        # Do not report untrained auxiliary heads as
        # meaningful classification or link results.
        if class_weight == 0:
            for key in (
                "threat_accuracy",
                "threat_macro_f1",
                "threat_confusion_matrix",
            ):
                auxiliary[key] = None

        if link_weight == 0:
            auxiliary["link_top1_accuracy"] = None
            auxiliary["mean_relational_surprise"] = None

        report["models"][name] = {
            "class_weight": class_weight,
            "link_weight": link_weight,
            "training": history,
            "calibration": calibration,
            "review_threshold": threshold,
            "uncertainty_threshold": uncertainty_threshold,
            "test": test_metrics,
            "auxiliary": auxiliary,
            "uncertainty": {
                "mean_entropy": float(entropy.mean()),
                "flag_rate": float(
                    (entropy > uncertainty_threshold).mean()
                ),
            },
        }

        torch.save({
            "model_name": "multitask_chronos",
            "experiment": name,
            "hidden_dim": args.hidden_dim,
            "history_window": args.history_window,
            "class_weight": class_weight,
            "link_weight": link_weight,
            "state_dict": model.state_dict(),
            "calibration": calibration,
            "review_threshold": threshold,
            "uncertainty_threshold": uncertainty_threshold,
        }, output / f"{name}.pt")

        print("\nTEST METRICS")

        print(json.dumps(
            report["models"][name]["test"],
            indent=2,
        ))

        print("\nAUXILIARY METRICS")

        print(json.dumps(auxiliary, indent=2))

        temporary = output / "report.tmp"

        temporary.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ) + "\n"
        )

        temporary.replace(output / "report.json")

    print("\nMULTI-TASK BENCHMARK COMPLETE")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocol",
        choices=("temporal", "independent"),
        default="independent",
    )

    parser.add_argument("--seed", type=int, default=107)
    parser.add_argument("--events", type=int, default=240)
    parser.add_argument("--campaigns", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--history-window", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--review-budget", type=float, default=0.15)

    parser.add_argument(
        "--output",
        default="experiments/multitask/benchmark",
    )

    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
