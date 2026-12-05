"""Small CPU model over two relation-typed causal neighborhoods (device and institution)."""

import hashlib
import json
from pathlib import Path
import numpy as np


def normalize(raw):
    x = np.asarray(raw, dtype=float).reshape(-1, 4)
    return np.column_stack(
        (
            np.clip(x[:, 0] / 8, 0, 1),
            np.exp(-np.clip(x[:, 1], 0, 720) / 24),
            np.clip(x[:, 2:], 0, 1),
        )
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


class Network:
    def __init__(self, weights, graph=True):
        self.w = {k: np.asarray(v, dtype=float) for k, v in weights.items()}
        self.graph = graph

    @classmethod
    def init(cls, seed, graph):
        rng = np.random.default_rng(seed)
        return cls(
            {
                "self": rng.normal(0, 0.4, (2 if graph else 4, 10)),
                "device": rng.normal(0, 0.4, (1, 10)),
                "institution": rng.normal(0, 0.4, (1, 10)),
                "bias": np.zeros(10),
                "head": rng.normal(0, 0.3, (10, 1)),
                "offset": np.zeros(1),
            },
            graph,
        )

    def forward(self, x):
        w = self.w
        if self.graph:
            # Separate transformations for the pooled prior device and institution messages.
            d = np.tanh(x[:, 2:3] @ w["device"])
            i = np.tanh(x[:, 3:4] @ w["institution"])
            z = x[:, :2] @ w["self"] + d + i
        else:
            z = x @ w["self"]
            d = i = None
        h = np.tanh(z + w["bias"])
        return sigmoid(h @ w["head"] + w["offset"]), h, d, i

    def fit(self, x, y, seed):
        rng = np.random.default_rng(seed)
        for _ in range(65):
            for batch in np.array_split(rng.permutation(len(y)), max(1, len(y) // 96)):
                a = x[batch]
                p, h, d, i = self.forward(a)
                delta = (p - y[batch, None]) / len(batch)
                e = (delta @ self.w["head"].T) * (1 - h * h)
                gradients = {
                    "head": h.T @ delta,
                    "offset": delta.sum(0),
                    "bias": e.sum(0),
                    "self": (a[:, :2] if self.graph else a).T @ e,
                }
                if self.graph:
                    gradients.update(
                        device=a[:, 2:3].T @ (e * (1 - d * d)),
                        institution=a[:, 3:4].T @ (e * (1 - i * i)),
                    )
                for k, g in gradients.items():
                    self.w[k] -= 0.13 * g


def load(path):
    raw = Path(path).read_bytes()
    return Network(json.loads(raw)["weights"]), hashlib.sha256(raw).hexdigest()
