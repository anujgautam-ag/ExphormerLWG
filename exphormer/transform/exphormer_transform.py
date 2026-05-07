"""
Pre-transform that adds Exphormer's overlay edges to a PyG Data object.

This file is the *static* path: at dataset-build time we attach a fixed
expander-graph edge_index plus virtual-node edges to every graph. This
is the original Exphormer behavior, and we keep it for fair comparison
against our Dynamic variant.

For the Dynamic variant (Pitch A), see dynamic_exphormer_layer.py: the
expander edges are resampled inside `forward()` for every layer.
"""

from typing import Optional

import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

from .topology_factory import make_topology


class ExphormerTransform(BaseTransform):
    """Attach overlay edges (expander/topology + virtual nodes) to a graph.

    Adds three new tensors to each Data object:
        - `expander_edge_index`  : edges from the random topology
        - `expander_edge_attr`   : zero-initialized edge features so
                                   the layer can shape them later
        - `num_virtual_nodes`    : how many virtual nodes to splice in
                                   inside the layer's forward()

    The local edges (i.e. the input graph's E) are the standard PyG
    `edge_index`, untouched.
    """

    def __init__(
        self,
        topology: str = "expander",
        degree: int = 8,
        num_virtual_nodes: int = 1,
        seed: Optional[int] = None,
        topology_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        self.topology = topology
        self.degree = degree
        self.num_virtual_nodes = num_virtual_nodes
        self.seed = seed
        self.topology_kwargs = topology_kwargs or {}

    def __call__(self, data: Data) -> Data:
        n = data.num_nodes
        if n is None:
            n = int(data.x.size(0))

        # 1. Topology overlay (skip when num_nodes < 2)
        if n >= 2 and self.degree > 0:
            edge_index = make_topology(
                topology=self.topology,
                num_nodes=n,
                degree=self.degree,
                seed=self.seed,
                **self.topology_kwargs,
            )
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)

        data.expander_edge_index = edge_index
        data.expander_edge_attr = torch.zeros(
            edge_index.size(1), 1, dtype=torch.float
        )

        # 2. Virtual-node bookkeeping (the layer materializes the edges
        #    on the fly so we don't blow up memory in the dataset).
        data.num_virtual_nodes = torch.tensor(
            [self.num_virtual_nodes], dtype=torch.long
        )

        return data

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"topology={self.topology}, "
            f"degree={self.degree}, "
            f"num_virtual_nodes={self.num_virtual_nodes})"
        )
