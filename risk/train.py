"""Temporal synthetic evaluation. Only observations earlier than each event enter messages."""

import argparse, json
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
from model import Network, normalize


def generate(seed, n):
    rng = np.random.default_rng(seed)
    history = defaultdict(lambda: deque(maxlen=12))
    rows, labels = [], []
    for t in range(n):
        inst = int(rng.integers(8))
        dev = int(rng.integers(25))
        dk, ik = (inst, dev), (inst,)

        def pooled(key):
            past = [(at, p) for at, p in history[key] if t - at <= 1800]
            return sum(p for _, p in past) / max(1, len(past))

        d, i = pooled(dk), pooled(ik)
        burst = bool(rng.random() < 0.10)
        failures = int(rng.poisson(5 if burst else 0.55))
        age = float(rng.exponential(12 if burst else 160))
        features = [failures, age, d, i]
        latent = (
            -4.8
            + 5.0 * min(1, failures / 8)
            + 2.3 * np.exp(-age / 24)
            + 2.0 * d
            + 0.9 * i
        )
        labels.append(int(rng.random() < 1 / (1 + np.exp(-latent))))
        rows.append(features)
        pressure = min(1, failures / 8)
        history[dk].append((t, pressure))
        history[ik].append((t, pressure))
    return normalize(rows), np.array(labels)


def metrics(p, y, threshold):
    ordered = y[np.argsort(-p, kind="stable")]
    precision = np.cumsum(ordered) / np.arange(1, len(y) + 1)
    return {
        "average_precision": float((precision * ordered).sum() / max(1, y.sum())),
        "prevalence": float(y.mean()),
        "brier": float(((p - y) ** 2).mean()),
        "review_rate": float((p >= threshold).mean()),
        "recall": float(((p >= threshold) & (y == 1)).sum() / max(1, y.sum())),
    }


def main(output):
    reports = []
    for seed in [17, 23, 31, 43, 59]:
        x, y = generate(seed, 4800)
        row = {"seed": seed}
        for graph, name in [(False, "feature_matched_mlp"), (True, "typed_mean_gnn")]:
            net = Network.init(seed, graph)
            net.fit(x[:2880], y[:2880], seed)
            # Bound the validation review queue to roughly 8% under the simulated mix.
            threshold = float(np.quantile(net.forward(x[2880:3840])[0], 0.92))
            row[name] = metrics(net.forward(x[3840:])[0].ravel(), y[3840:], threshold)
            row[name]["threshold"] = threshold
            if graph and seed == 17:
                output.write_text(
                    json.dumps(
                        {
                            "threshold": threshold,
                            "seed": seed,
                            "weights": {k: v.tolist() for k, v in net.w.items()},
                        },
                        sort_keys=True,
                    )
                )
        reports.append(row)
    output.with_name("evaluation.json").write_text(
        json.dumps(
            {
                "events_per_seed": 4800,
                "ordered_split": [2880, 960, 960],
                "runs": reports,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("weights.json")
    )
    main(parser.parse_args().output)
