"""
Dynamic Exphormer attention layer.

This is the heart of Pitch A: "Dynamic Exphormer". The original Exphormer
paper samples one random expander graph per *dataset graph* and reuses
the same shortcuts in every transformer layer. Our hypothesis: this
wastes the freedom that random expanders give us. If layer 1 uses the
shortcut A -> Z, then in layer 2 the receptive field around A has
already absorbed Z's information; sending A -> Z again is redundant.

The dynamic variant resamples a fresh expander (or other topology) per
layer, per forward pass. The downstream effects we expect to see:

    1.  Faster receptive-field growth  -- in expectation, every node
        sees an exponentially larger set of nodes after k layers.
    2.  Edge dropout regularization    -- no two consecutive layers
        share the same shortcut, which combats overfitting.
    3.  Smaller diameter on average    -- we sample from the *space*
        of expanders rather than committing to a single instance.

The cost is negligible: generating a permutation-based expander is O(n)
and happens once per layer per batch on the CPU, then we move it to GPU.
For very large graphs we cache the topology per-graph-size and refresh
it every K steps; see `regenerate_every` below.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .exphormer_layer import ExphormerAttention
from ..transform.topology_factory import make_topology


class DynamicExphormerLayer(nn.Module):
    """Exphormer block that resamples its overlay graph each forward pass.

    Args:
        hidden_dim: Per-token feature dimension.
        num_heads:  Number of attention heads.
        ffn_dim:    Hidden dim of the feedforward sub-layer.
        dropout:    Residual dropout.
        topology:   One of {"expander", "small_world", "scale_free", "erdos_renyi"}.
                    This is what makes the layer a clean drop-in for Pitch C
                    *as well*: we can run Dynamic + Small-World, etc.
        degree:     Average degree of the overlay graph.
        regenerate_every: If set to k > 1, only regenerate the topology
                          every k forward passes. Useful for very large
                          graphs where regeneration is non-trivial.
        topology_kwargs: Per-topology hyperparameters (e.g. rewire_prob).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        ffn_dim: Optional[int] = None,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        topology: str = "expander",
        degree: int = 8,
        regenerate_every: int = 1,
        topology_kwargs: Optional[dict] = None,
        use_edge_features: bool = True,
    ):
        super().__init__()
        ffn_dim = ffn_dim if ffn_dim is not None else 2 * hidden_dim

        self.attn = ExphormerAttention(
            hidden_dim, num_heads, attn_dropout,
            use_edge_features=use_edge_features,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

        # Virtual node embedding lives per-layer; this matches what we
        # do in the static layer and keeps them comparable parameter-wise.
        self.virtual_token = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.normal_(self.virtual_token, std=0.02)

        self.topology = topology
        self.degree = degree
        self.regenerate_every = max(1, regenerate_every)
        self.topology_kwargs = topology_kwargs or {}

        # Cache the most recently sampled overlay so we don't regenerate
        # every single step when `regenerate_every > 1`. Indexed by the
        # batch's number of nodes so different batch sizes don't collide.
        self._cache: dict[int, torch.Tensor] = {}
        self._step_counter: dict[int, int] = {}

    # ----------------------------------------------------------- #
    #  Sampler                                                    #
    # ----------------------------------------------------------- #
    def _sample_overlay(self, num_nodes: int, device) -> torch.Tensor:
        """Return a fresh edge_index for this forward pass."""
        cnt = self._step_counter.get(num_nodes, 0)
        cached = self._cache.get(num_nodes)
        if cached is not None and cnt % self.regenerate_every != 0:
            self._step_counter[num_nodes] = cnt + 1
            return cached

        ei = make_topology(
            topology=self.topology,
            num_nodes=num_nodes,
            degree=self.degree,
            seed=None,                      # truly random per call
            **self.topology_kwargs,
        ).to(device)

        self._cache[num_nodes] = ei
        self._step_counter[num_nodes] = cnt + 1
        return ei

    # ----------------------------------------------------------- #
    #  Forward                                                    #
    # ----------------------------------------------------------- #
    def forward(self, batch):
        x = batch.x
        local_ei = batch.edge_index
        N = x.size(0)
        device = x.device

        # 1. Resample overlay edges *now*. This is the entire trick.
        #    When the input is a PyG Batch, we sample a fresh overlay for
        #    each constituent graph and concat with the right offsets, so
        #    expander edges never jump across graph boundaries. For a
        #    plain Data object (no `batch` attribute) we just sample once
        #    over all nodes.
        ptr = getattr(batch, "ptr", None)
        if self.degree > 0 and N >= 2:
            if ptr is not None and ptr.numel() > 1:
                pieces = []
                ptr_list = ptr.tolist()
                for i in range(len(ptr_list) - 1):
                    n_i = ptr_list[i + 1] - ptr_list[i]
                    if n_i < 2:
                        continue
                    ei_i = self._sample_overlay(n_i, device)
                    pieces.append(ei_i + ptr_list[i])  # offset into super-graph
                expander_ei = (torch.cat(pieces, dim=1) if pieces
                               else torch.zeros(2, 0, dtype=torch.long, device=device))
            else:
                expander_ei = self._sample_overlay(N, device)
        else:
            expander_ei = torch.zeros(2, 0, dtype=torch.long, device=device)

        # 2. Splice virtual nodes (same as the static layer).
        #    On batched data, num_virtual_nodes is a [B]-shaped tensor; all
        #    graphs share the same value, so flatten()[0] is correct.
        nv_attr = getattr(batch, "num_virtual_nodes", None)
        if nv_attr is None or nv_attr.numel() == 0:
            n_virtual = 0
        else:
            n_virtual = int(nv_attr.flatten()[0].item())
        if n_virtual > 0:
            v_tokens = self.virtual_token.expand(n_virtual, -1)
            x_aug = torch.cat([x, v_tokens], dim=0)
            real_idx = torch.arange(N, device=device)
            virt_idx = torch.arange(N, N + n_virtual, device=device)
            v_src = virt_idx.repeat_interleave(N)
            v_dst = real_idx.repeat(n_virtual)
            v_ei_a = torch.stack([v_src, v_dst], dim=0)
            v_ei_b = torch.stack([v_dst, v_src], dim=0)
            virtual_ei = torch.cat([v_ei_a, v_ei_b], dim=1)
        else:
            x_aug = x
            virtual_ei = torch.zeros(2, 0, dtype=torch.long, device=device)

        # 3. Build the union edge_index + edge-type vector.
        edge_lists, type_lists = [], []
        if local_ei is not None and local_ei.numel() > 0:
            edge_lists.append(local_ei)
            type_lists.append(torch.zeros(local_ei.size(1),
                                          dtype=torch.long, device=device))
        if expander_ei.numel() > 0:
            edge_lists.append(expander_ei)
            type_lists.append(torch.ones(expander_ei.size(1),
                                         dtype=torch.long, device=device))
        if virtual_ei.numel() > 0:
            edge_lists.append(virtual_ei)
            type_lists.append(torch.full((virtual_ei.size(1),), 2,
                                         dtype=torch.long, device=device))

        if not edge_lists:
            return batch
        union_ei = torch.cat(edge_lists, dim=1)
        edge_type = torch.cat(type_lists, dim=0)

        # 4. Pre-norm transformer block.
        h = self.norm1(x_aug)
        h = self.attn(h, union_ei, edge_type)
        x_aug = x_aug + self.dropout(h)
        x_aug = x_aug + self.dropout(self.ffn(self.norm2(x_aug)))

        batch.x = x_aug[:N]
        return batch
