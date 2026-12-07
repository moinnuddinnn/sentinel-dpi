"""Conventional neural baselines for CORTEX."""

from torch import nn

from risk.cortex.models.common import neighborhood_features


class LogisticBaseline(nn.Module):

    def __init__(self):
        super().__init__()

        self.classifier = nn.Linear(48, 1)

    def forward(self, graph):
        x = neighborhood_features(graph)

        return self.classifier(x).squeeze(-1)


class MLPBaseline(nn.Module):

    def __init__(self, hidden_dim=64):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(48, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, graph):
        x = neighborhood_features(graph)

        return self.classifier(x).squeeze(-1)
