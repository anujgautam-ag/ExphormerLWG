"""
GraphGPS-style hybrid block.

One layer of the hybrid model is:

    h = MPNN(h) + Exphormer(h)

where the two streams operate in parallel and their outputs are summed
(other variants like sequential composition exist; this is the simplest
and matches the GraphGPS recipe). The Exphormer half can be either the
static layer (paper baseline) or the dynamic layer (our Pitch A).
"""

import copy

import torch
import torch.nn as nn

from .local_mpnn import GatedGCNLayer
from .exphormer_layer import ExphormerLayer
from .dynamic_exphormer_layer import DynamicExphormerLayer


class GPSExphormerBlock(nn.Module):
    """One block: parallel MPNN + Exphormer streams, summed."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        ffn_dim: int | None = None,
        use_mpnn: bool = True,
        # Exphormer-specific knobs:
        dynamic: bool = False,
        topology: str = "expander",
        expander_degree: int = 8,
        regenerate_every: int = 1,
        topology_kwargs: dict | None = None,
    ):
        super().__init__()
        self.use_mpnn = use_mpnn
        self.mpnn = GatedGCNLayer(hidden_dim, dropout) if use_mpnn else None

        if dynamic:
            self.attn = DynamicExphormerLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
                attn_dropout=attn_dropout,
                topology=topology,
                degree=expander_degree,
                regenerate_every=regenerate_every,
                topology_kwargs=topology_kwargs,
            )
        else:
            self.attn = ExphormerLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
                attn_dropout=attn_dropout,
            )

    def forward(self, batch):
        # Two parallel streams operating on a *copy* of node features.
        x_in = batch.x
        if self.use_mpnn:
            mp_batch = self.mpnn(_clone_batch_x(batch))
            mp_out = mp_batch.x
        else:
            mp_out = 0.0

        attn_batch = self.attn(_clone_batch_x(batch))
        attn_out = attn_batch.x

        batch.x = x_in + (mp_out if self.use_mpnn else 0) + attn_out
        return batch


def _clone_batch_x(batch):
    """Lightweight clone -- only `x` needs to be a fresh tensor; the
    edge tensors are shared (we never mutate them in-place)."""
    new_batch = copy.copy(batch)
    new_batch.x = batch.x.clone()
    return new_batch
