"""
Topology Factory for Exphormer.

This module is the heart of Pitch C: "Small-World Exphormer". It implements
a unified interface for generating sparse overlay graphs of many different
random-graph topologies, so that the same Exphormer attention layer can be
benchmarked across:

    - Random regular EXPANDER  (the original Exphormer choice)
    - Watts-Strogatz SMALL-WORLD
    - Barabasi-Albert SCALE-FREE
    - Erdos-Renyi RANDOM (with thresholding to keep ~O(n) edges)

Each generator returns an `edge_index` tensor of shape [2, E] in PyTorch
Geometric format, on the same device as the input.

The topology choice is purely a hyperparameter; nothing else in the
Exphormer pipeline needs to change. This is critical for the ablation
study where we replace the expander while holding everything else fixed.
"""

from __future__ import annotations

import math
from typing import Optional

import networkx as nx
import numpy as np
import torch


# ------------------------------------------------------------------ #
#  1.  RANDOM REGULAR EXPANDER  (original Exphormer)                 #
# ------------------------------------------------------------------ #
def generate_expander_edges(
    num_nodes: int,
    degree: int = 8,
    seed: Optional[int] = None,
    near_ramanujan_check: bool = False,
) -> torch.Tensor:
    """Generate a random d-regular near-Ramanujan graph using the
    permutation-based construction analyzed by Friedman (2003).

    For an even degree d, we pick d/2 random permutations pi_1, ..., pi_{d/2}
    of [n] and add the edges (i, pi_j(i)) and (i, pi_j^{-1}(i)).
    With high probability the result is a near-Ramanujan expander.

    Args:
        num_nodes:  Number of nodes in the original graph.
        degree:     Target regular degree (rounded up to even).
        seed:       RNG seed for reproducibility.
        near_ramanujan_check: If True, regenerate when the spectral gap
                              is too small. Default False because for the
                              sizes we care about the failure rate is tiny.

    Returns:
        edge_index of shape [2, E] (undirected, both directions stored).
    """
    rng = np.random.default_rng(seed)
    if degree % 2 == 1:
        degree += 1
    if num_nodes <= degree:
        # Falls back to a complete graph for tiny inputs.
        rows, cols = np.where(~np.eye(num_nodes, dtype=bool))
        return torch.tensor(np.stack([rows, cols]), dtype=torch.long)

    half_d = degree // 2
    edges_set = set()

    for _ in range(half_d):
        perm = rng.permutation(num_nodes)
        for i in range(num_nodes):
            j = int(perm[i])
            if i == j:
                continue            # drop self-loops
            edges_set.add((i, j))
            edges_set.add((j, i))   # store reverse for undirected

    if near_ramanujan_check:
        if not _is_near_ramanujan(edges_set, num_nodes, degree):
            # one retry is enough in practice
            return generate_expander_edges(
                num_nodes, degree, None if seed is None else seed + 1, False
            )

    edge_index = torch.tensor(list(edges_set), dtype=torch.long).t().contiguous()
    return edge_index


def _is_near_ramanujan(edges, n, d, threshold_factor: float = 1.1) -> bool:
    """Cheap spectral check: build the adjacency, compute lambda_2, compare
    against (1+epsilon)*2*sqrt(d-1). Only used when explicitly requested."""
    A = np.zeros((n, n), dtype=np.float32)
    for u, v in edges:
        A[u, v] = 1.0
    eigs = np.linalg.eigvalsh(A)
    lam2 = max(abs(eigs[-2]), abs(eigs[0]))
    bound = threshold_factor * 2.0 * math.sqrt(d - 1)
    return lam2 <= bound


# ------------------------------------------------------------------ #
#  2.  WATTS-STROGATZ  SMALL-WORLD                                   #
# ------------------------------------------------------------------ #
def generate_small_world_edges(
    num_nodes: int,
    degree: int = 8,
    rewire_prob: float = 0.2,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Watts-Strogatz small-world graph.

    Starts from a regular ring lattice where every node is connected to
    its `degree` nearest neighbors, then rewires each edge with
    probability `rewire_prob` to a random target. This preserves the
    notion of *locality* (most edges still go to nearby nodes) while
    introducing a few long-range shortcuts -- the small-world property.

    The hypothesis we test: if locality matters for graph data, then
    small-world should not be strictly worse than a random expander
    despite weaker spectral guarantees.
    """
    if num_nodes < degree + 1:
        return generate_expander_edges(num_nodes, degree, seed=seed)

    G = nx.watts_strogatz_graph(
        n=num_nodes, k=degree, p=rewire_prob,
        seed=seed if seed is not None else None,
    )
    return _nx_to_edge_index(G)


# ------------------------------------------------------------------ #
#  3.  BARABASI-ALBERT  SCALE-FREE                                   #
# ------------------------------------------------------------------ #
def generate_scale_free_edges(
    num_nodes: int,
    degree: int = 8,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Barabasi-Albert preferential attachment graph.

    Each new node attaches to `m` existing nodes with probability
    proportional to their current degree, producing a power-law degree
    distribution. This creates "hub" nodes -- a useful contrast to
    expanders, where degree is uniform.

    We choose m = degree // 2 so that the average degree of the resulting
    graph is ~degree, matching the budget of the expander baseline.
    """
    m = max(1, degree // 2)
    if num_nodes <= m + 1:
        return generate_expander_edges(num_nodes, degree, seed=seed)

    G = nx.barabasi_albert_graph(
        n=num_nodes, m=m,
        seed=seed if seed is not None else None,
    )
    return _nx_to_edge_index(G)


# ------------------------------------------------------------------ #
#  4.  ERDOS-RENYI  (sanity-check baseline)                          #
# ------------------------------------------------------------------ #
def generate_erdos_renyi_edges(
    num_nodes: int,
    degree: int = 8,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Erdos-Renyi G(n, p) with p tuned to give ~`degree` average degree.

    Included as a baseline to disentangle "any random graph" from the
    specific properties of expanders.
    """
    if num_nodes < 2:
        return torch.zeros(2, 0, dtype=torch.long)
    p = min(1.0, degree / max(num_nodes - 1, 1))
    G = nx.erdos_renyi_graph(
        n=num_nodes, p=p,
        seed=seed if seed is not None else None,
    )
    return _nx_to_edge_index(G)


# ------------------------------------------------------------------ #
#  Unified dispatch                                                  #
# ------------------------------------------------------------------ #
TOPOLOGY_REGISTRY = {
    "expander":    generate_expander_edges,
    "small_world": generate_small_world_edges,
    "scale_free":  generate_scale_free_edges,
    "erdos_renyi": generate_erdos_renyi_edges,
}


def make_topology(
    topology: str,
    num_nodes: int,
    degree: int = 8,
    seed: Optional[int] = None,
    **kwargs,
) -> torch.Tensor:
    """Single entry point used by the Exphormer layer.

    `kwargs` is passed through so per-topology hyperparameters (e.g.
    `rewire_prob` for small-world) flow through cleanly.
    """
    topology = topology.lower()
    if topology not in TOPOLOGY_REGISTRY:
        raise ValueError(
            f"Unknown topology '{topology}'. "
            f"Available: {list(TOPOLOGY_REGISTRY.keys())}"
        )
    fn = TOPOLOGY_REGISTRY[topology]
    return fn(num_nodes=num_nodes, degree=degree, seed=seed, **kwargs)


# ------------------------------------------------------------------ #
#  Helpers                                                           #
# ------------------------------------------------------------------ #
def _nx_to_edge_index(G: nx.Graph) -> torch.Tensor:
    """Convert an undirected networkx graph to PyG edge_index, both directions."""
    if G.number_of_edges() == 0:
        return torch.zeros(2, 0, dtype=torch.long)
    src, dst = zip(*G.edges())
    src = list(src) + list(dst)
    dst2 = list(dst) + list(src[: len(dst)])
    edge_index = torch.tensor([src, dst2], dtype=torch.long)
    return edge_index
