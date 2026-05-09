"""
Static Exphormer attention layer.

This is the faithful reproduction of the original paper. The expander
edges and virtual-node edges are built once (in the dataset transform),
then every layer just runs sparse attention over the union of:

    H = E_local  union  E_expander  union  E_virtual

with a single shared multi-head attention mechanism. A small
edge-type embedding lets the layer distinguish the three sources.

For the dynamic variant (re-sampling expander edges per layer), see
`dynamic_exphormer_layer.py`.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax


class ExphormerAttention(nn.Module):
    """Multi-head sparse attention over an arbitrary edge set."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        edge_dim: Optional[int] = None,
        use_edge_features: bool = True,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, \
            "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_edge_features = use_edge_features

        # Q, K, V projections (single linear, then split per-head)
        self.W_q = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_k = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_out = nn.Linear(hidden_dim, hidden_dim, bias=True)

        if use_edge_features:
            edge_dim = edge_dim if edge_dim is not None else hidden_dim
            self.W_e = nn.Linear(edge_dim, hidden_dim, bias=True)

        # Edge-type embedding -- 3 types: local, expander, virtual.
        # Projects into the same hidden_dim so it can be added to keys.
        self.edge_type_emb = nn.Embedding(3, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,                       # [N, hidden_dim]
        edge_index: torch.Tensor,              # [2, E]
        edge_type: torch.Tensor,               # [E] -- 0/1/2
        edge_attr: Optional[torch.Tensor] = None,  # [E, edge_dim]
    ) -> torch.Tensor:
        N = x.size(0)
        H, D = self.num_heads, self.head_dim

        q = self.W_q(x).view(N, H, D)
        k = self.W_k(x).view(N, H, D)
        v = self.W_v(x).view(N, H, D)

        src, dst = edge_index[0], edge_index[1]
        # Source/target features per edge.
        q_dst = q[dst]                    # the "query node" of this edge
        k_src = k[src]                    # the "key" being attended to
        v_src = v[src]

        # Edge-type bias -- helps the model distinguish "this neighbor came
        # from the input graph" vs "this came from the expander."
        et = self.edge_type_emb(edge_type).view(-1, H, D)
        k_src = k_src + et

        if self.use_edge_features and edge_attr is not None:
            ea = self.W_e(edge_attr).view(-1, H, D)
            k_src = k_src + ea
            v_src = v_src + ea

        # Per-head scaled-dot-product over edges.
        scores = (q_dst * k_src).sum(dim=-1) * self.scale  # [E, H]

        # Softmax across edges sharing the same destination -- this is
        # the sparse equivalent of the row-softmax in dense attention.
        alpha = softmax(scores, dst, num_nodes=N)
        alpha = self.dropout(alpha)

        # Aggregate values weighted by alpha. We do head-wise scatter-add.
        out = torch.zeros(N, H, D, device=x.device, dtype=x.dtype)
        weighted = v_src * alpha.unsqueeze(-1)             # [E, H, D]
        # scatter_add_ accumulates messages from all incoming edges.
        out.index_add_(0, dst, weighted)

        out = out.reshape(N, self.hidden_dim)
        return self.W_out(out)


class ExphormerLayer(nn.Module):
    """One Exphormer transformer block: Attention + FFN with residuals.

    This layer expects `expander_edge_index` and `num_virtual_nodes` to
    be present on the batch (added by `ExphormerTransform`). At runtime
    we materialize the virtual-node edges on the fly so the dataset
    object stays small and batch-friendly.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        ffn_dim: Optional[int] = None,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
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

        # Learnable virtual-node embedding, replicated per virtual node
        # at forward time. One vector is enough -- positional info comes
        # from the global connectivity itself.
        self.virtual_token = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.normal_(self.virtual_token, std=0.02)

    def forward(self, batch):
        x = batch.x
        local_ei = batch.edge_index
        expander_ei = getattr(batch, "expander_edge_index", None)
        # On batched data, num_virtual_nodes is a [B]-shaped tensor (one per
        # graph). All graphs in the batch share the same transform settings,
        # so any element gives the right answer; .item() on the whole tensor
        # would raise "a Tensor with B elements cannot be converted to Scalar".
        nv_attr = getattr(batch, "num_virtual_nodes", None)
        if nv_attr is None:
            n_virtual = 0
        elif nv_attr.numel() == 0:
            n_virtual = 0
        else:
            n_virtual = int(nv_attr.flatten()[0].item())

        N = x.size(0)

        # 1. Splice in virtual nodes for this forward pass.
        if n_virtual > 0:
            v_tokens = self.virtual_token.expand(n_virtual, -1)
            x_aug = torch.cat([x, v_tokens], dim=0)
            # Each virtual node attends to/from every real node.
            real_idx = torch.arange(N, device=x.device)
            virt_idx = torch.arange(N, N + n_virtual, device=x.device)
            v_src = virt_idx.repeat_interleave(N)
            v_dst = real_idx.repeat(n_virtual)
            v_ei_a = torch.stack([v_src, v_dst], dim=0)
            v_ei_b = torch.stack([v_dst, v_src], dim=0)
            virtual_ei = torch.cat([v_ei_a, v_ei_b], dim=1)
        else:
            x_aug = x
            virtual_ei = torch.zeros(2, 0, dtype=torch.long, device=x.device)

        # 2. Build a single union edge_index plus a parallel edge_type tag.
        edge_lists = []
        type_lists = []

        if local_ei is not None and local_ei.numel() > 0:
            edge_lists.append(local_ei)
            type_lists.append(torch.zeros(local_ei.size(1),
                                          dtype=torch.long, device=x.device))
        if expander_ei is not None and expander_ei.numel() > 0:
            edge_lists.append(expander_ei.to(x.device))
            type_lists.append(torch.ones(expander_ei.size(1),
                                         dtype=torch.long, device=x.device))
        if virtual_ei.numel() > 0:
            edge_lists.append(virtual_ei)
            type_lists.append(torch.full((virtual_ei.size(1),), 2,
                                         dtype=torch.long, device=x.device))

        if len(edge_lists) == 0:
            return batch  # no edges, no-op

        union_ei = torch.cat(edge_lists, dim=1)
        edge_type = torch.cat(type_lists, dim=0)

        # 3. Attention + FFN with pre-norm residuals.
        h = self.norm1(x_aug)
        h = self.attn(h, union_ei, edge_type)
        x_aug = x_aug + self.dropout(h)
        x_aug = x_aug + self.dropout(self.ffn(self.norm2(x_aug)))

        # 4. Drop the virtual rows before returning -- we never write
        #    predictions for them.
        batch.x = x_aug[:N]
        return batch
