"""Generate figures from completed benchmark reports."""

import argparse
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def visualize(report_path):
    report_path = Path(report_path)

    report = json.loads(
        report_path.read_text()
    )

    models = report["models"]
    output = report_path.parent

    names = list(models)

    scores = [
        models[name]["test"]["average_precision"]
        for name in names
    ]

    prevalence = models[names[0]][
        "test"
    ]["positive_prevalence"]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(names, scores)

    ax.axhline(
        prevalence,
        linestyle="--",
        label="Positive prevalence baseline",
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Average precision")
    ax.set_title("SENTINEL — Held-out Model Comparison")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "model_comparison.png",
        dpi=180,
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    for name in names:
        history = models[name]["training"]["history"]

        ax.plot(
            [row["epoch"] for row in history],
            [row["validation_ap"] for row in history],
            marker=".",
            label=name.upper(),
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation average precision")
    ax.set_ylim(0, 1)
    ax.set_title("SENTINEL — Neural Learning Curves")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "learning_curves.png",
        dpi=180,
    )

    plt.close(fig)

    print("Figures generated in:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("report")

    args = parser.parse_args()

    visualize(args.report)
