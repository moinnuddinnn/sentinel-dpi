"""SENTINEL heterogeneous graph transformer."""

import torch
from torch import nn
from torch_geometric.nn import HGTConv

from risk.cortex.graph.schema import (
    FEATURE_DIMENSIONS,
    NODE_TYPES,
    metadata,
)


class SentinelHGT(nn.Module):

    def __init__(
        self,
        hidden_dim=64,
        heads=4,
        layers=2,
        dropout=0.15,
    ):
        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by heads"
            )

        self.projections = nn.ModuleDict({
            node_type: nn.Linear(
                FEATURE_DIMENSIONS[node_type],
                hidden_dim,
            )
            for node_type in NODE_TYPES
        })

        self.convolutions = nn.ModuleList([
            HGTConv(
                hidden_dim,
                hidden_dim,
                metadata(),
                heads=heads,
            )
            for _ in range(layers)
        ])

        self.norms = nn.ModuleList([
            nn.ModuleDict({
                node_type: nn.LayerNorm(hidden_dim)
                for node_type in NODE_TYPES
            })
            for _ in range(layers)
        ])

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode(self, graph):
        embeddings = {
            node_type: self.activation(
                self.projections[node_type](features)
            )
            for node_type, features in graph.x_dict.items()
        }

        for convolution, norms in zip(
            self.convolutions,
            self.norms,
        ):
            updated = convolution(
                embeddings,
                graph.edge_index_dict,
            )

            embeddings = {
                node_type: (
                    norms[node_type](
                        previous + self.dropout(
                            self.activation(updated[node_type])
                        )
                    )
                    if updated.get(node_type) is not None
                    else previous
                )
                for node_type, previous in embeddings.items()
            }

        return embeddings

    def forward(self, graph):
        embeddings = self.encode(graph)

        return self.risk_head(
            embeddings["request"]
        ).squeeze(-1)

    @torch.no_grad()
    def predict_risk(self, graph):
        return torch.sigmoid(self(graph))
