"""GraphSAGE and relational GCN comparison models."""

from torch import nn
from torch_geometric.nn import SAGEConv, RGCNConv

from risk.cortex.graph.schema import EDGE_TYPES
from risk.cortex.models.common import homogeneous_graph


class GraphSAGEBaseline(nn.Module):

    def __init__(self, hidden_dim=32):
        super().__init__()

        self.first = SAGEConv(16, hidden_dim)
        self.second = SAGEConv(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, graph):
        x, edges, _, requests = homogeneous_graph(graph)

        x = self.dropout(
            self.activation(
                self.norm1(self.first(x, edges))
            )
        )

        x = self.activation(
            self.norm2(self.second(x, edges))
        )

        return self.head(x[requests]).squeeze(-1)


class RGCNBaseline(nn.Module):

    def __init__(self, hidden_dim=32):
        super().__init__()

        relations = len(EDGE_TYPES)

        self.first = RGCNConv(
            16,
            hidden_dim,
            num_relations=relations,
            num_bases=4,
        )

        self.second = RGCNConv(
            hidden_dim,
            hidden_dim,
            num_relations=relations,
            num_bases=4,
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, graph):
        x, edges, relations, requests = homogeneous_graph(graph)

        x = self.dropout(
            self.activation(
                self.norm1(
                    self.first(x, edges, relations)
                )
            )
        )

        x = self.activation(
            self.norm2(
                self.second(x, edges, relations)
            )
        )

        return self.head(x[requests]).squeeze(-1)
