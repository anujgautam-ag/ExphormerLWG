"""
End-to-end Exphormer model.

Stack:
    1. Atom/feature encoder (linear projection of node attrs)
    2. Optional positional encoding fusion
    3. N x GPSExphormerBlock
    4. Pooling head (graph-level) or per-node head (node-level)

The model is configured by a single dict; see configs/.
"""

from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.utils import scatter

from ..layer.gps_block import GPSExphormerBlock


class ExphormerModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        task: str = "graph",            # "graph" | "node"
        pool: str = "mean",             # only for graph-level tasks
        use_mpnn: bool = True,
        dynamic: bool = False,
        topology: str = "expander",
        expander_degree: int = 8,
        regenerate_every: int = 1,
        topology_kwargs: Optional[dict] = None,
        pe_dim: int = 0,                # extra positional-encoding dim
    ):
        super().__init__()
        self.task = task
        self.pool = pool

        self.input_proj = nn.Linear(in_dim + pe_dim, hidden_dim)

        self.blocks = nn.ModuleList([
            GPSExphormerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                attn_dropout=attn_dropout,
                use_mpnn=use_mpnn,
                dynamic=dynamic,
                topology=topology,
                expander_degree=expander_degree,
                regenerate_every=regenerate_every,
                topology_kwargs=topology_kwargs,
            )
            for _ in range(num_layers)
        ])

        self.head_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    # --------------------------------------------------------- #
    def forward(self, batch):
        # Concatenate any precomputed positional encodings.
        if hasattr(batch, "pe") and batch.pe is not None:
            x = torch.cat([batch.x, batch.pe], dim=-1)
        else:
            x = batch.x
        if x.dtype != torch.float32:
            x = x.float()

        batch.x = self.input_proj(x)
        for block in self.blocks:
            batch = block(batch)
        h = self.head_norm(batch.x)

        if self.task == "graph":
            # Mean-/sum-pool by batch index (PyG sets batch.batch).
            if hasattr(batch, "batch") and batch.batch is not None:
                idx = batch.batch
            else:
                idx = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
            pooled = scatter(h, idx, dim=0, reduce=self.pool)
            return self.head(pooled)
        else:
            return self.head(h)
