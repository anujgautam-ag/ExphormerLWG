"""
Local MPNN block used inside the GraphGPS-style hybrid.

We follow GraphGPS in interleaving each transformer layer with a local
message-passing layer. A small GatedGCN-style block is plenty for the
benchmarks we care about, and it keeps the layer count fair against
the reference numbers. We deliberately keep this short and readable
rather than pulling in the full PyG GatedGCN implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter


class GatedGCNLayer(nn.Module):
    """A condensed GatedGCN: multiplicative gating + node/edge updates."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.A = nn.Linear(hidden_dim, hidden_dim, bias=True)   # source
        self.B = nn.Linear(hidden_dim, hidden_dim, bias=True)   # destination
        self.C = nn.Linear(hidden_dim, hidden_dim, bias=True)   # edge gate
        self.D = nn.Linear(hidden_dim, hidden_dim, bias=True)   # node update
        self.norm_x = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        x = batch.x
        edge_index = batch.edge_index
        if edge_index is None or edge_index.numel() == 0:
            return batch

        src, dst = edge_index[0], edge_index[1]
        a, b = self.A(x), self.B(x)
        gate = torch.sigmoid(self.C(x[src]) + b[dst])
        msg = a[src] * gate
        agg = scatter(msg, dst, dim=0, dim_size=x.size(0), reduce="sum")

        out = x + F.relu(self.norm_x(self.D(x) + agg))
        batch.x = self.dropout(out)
        return batch
