"""Generate research figures from PRISM reports."""

import argparse
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def horizontal_plot(names, values, title, output):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(names, values)

    ax.axvline(0, linewidth=1)

    ax.invert_yaxis()

    ax.set_xlabel("Signed risk logit influence")
    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(output, dpi=180)

    plt.close(fig)


def visualize(path):
    path = Path(path)

    report = json.loads(path.read_text())

    explanations = report["explanations"]

    features = explanations[
        "features"
    ]["feature_importance"]

    horizontal_plot(
        [row["feature"] for row in features],
        [row["signed_attribution"] for row in features],
        "PRISM — Integrated Feature Attribution",
        path.parent / "feature_importance.png",
    )

    relations = explanations[
        "relationships"
    ]["relations"]

    horizontal_plot(
        [
            " / ".join(row["relation"])
            for row in relations
        ],
        [
            row["signed_influence"]
            for row in relations
        ],
        "PRISM — Graph Relationship Influence",
        path.parent / "relationship_importance.png",
    )

    entities = [
        row
        for row in explanations["entities"]["entities"]
        if row["memory_influence"] is not None
    ]

    if entities:
        horizontal_plot(
            [
                f"{row['node_type']}:{row['node_index']}"
                for row in entities
            ],
            [
                row["memory_influence"]
                for row in entities
            ],
            "PRISM — Recurrent Memory Influence",
            path.parent / "memory_importance.png",
        )

    print("PRISM figures generated in:", path.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("report")

    visualize(
        parser.parse_args().report
    )
