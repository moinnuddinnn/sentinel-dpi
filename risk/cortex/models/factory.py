"""Construct neural models from experiment configurations."""

from risk.cortex.models.baselines import (
    LogisticBaseline,
    MLPBaseline,
)
from risk.cortex.models.graph_baselines import (
    GraphSAGEBaseline,
    RGCNBaseline,
)
from risk.cortex.models.hgt import SentinelHGT


MODEL_NAMES = (
    "logistic",
    "mlp",
    "graphsage",
    "rgcn",
    "hgt",
)


def create_model(name, hidden_dim=32):
    if name == "logistic":
        return LogisticBaseline()

    if name == "mlp":
        return MLPBaseline(hidden_dim)

    if name == "graphsage":
        return GraphSAGEBaseline(hidden_dim)

    if name == "rgcn":
        return RGCNBaseline(hidden_dim)

    if name == "hgt":
        return SentinelHGT(
            hidden_dim=hidden_dim,
            heads=4,
            layers=2,
        )

    raise ValueError(f"Unknown model: {name}")
