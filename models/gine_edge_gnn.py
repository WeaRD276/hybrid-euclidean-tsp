from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv


class GINEEdgeGNN(nn.Module):
    """
    GIN with edge features (GINE, Hu et al., 2020) as an edge classifier.

    Same layout as EdgeGNN (node encoder, two message-passing layers, edge MLP), but the
    edge features enter every message: node i receives sum_j ReLU(h_j + W e_ji), so a node
    embedding can describe where its neighbours lie. In EdgeGNN (GraphConv) the edge
    features are seen only by the final edge MLP.

    Input:
        data.x:          [num_nodes, node_in_dim]
        data.edge_index: [2, num_edges]
        data.edge_attr:  [num_edges, edge_in_dim]

    Output:
        logits: [num_edges]
    """

    def __init__(
        self,
        node_in_dim: int = 2,
        edge_in_dim: int = 3,
        hidden_dim: int = 64,
    ):
        super().__init__()

        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.conv1 = GINEConv(self._mlp(hidden_dim), edge_dim=edge_in_dim)
        self.conv2 = GINEConv(self._mlp(hidden_dim), edge_dim=edge_in_dim)

        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _mlp(hidden_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, data) -> torch.Tensor:
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        h = self.node_encoder(data.x)
        h = F.relu(self.conv1(h, edge_index, edge_attr))
        h = F.relu(self.conv2(h, edge_index, edge_attr))

        edge_features = torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr], dim=-1)
        return self.edge_mlp(edge_features).squeeze(-1)
