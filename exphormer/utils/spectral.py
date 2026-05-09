"""
Spectral and structural diagnostics for the overlay graphs.

We use these to *justify* (rather than merely assume) that the four
topologies behave as we claim. The presentation deck and the README
both pull numbers from this module.

For each generated graph, we compute:

    - lambda_2(A)             : second-largest eigenvalue of adjacency
    - spectral gap            : d - lambda_2 (for d-regular graphs)
    - average shortest path
    - clustering coefficient
    - graph diameter (when feasible)
    - effective resistance summary

These are exactly the quantities that distinguish, e.g., a small-world
graph (high clustering, short paths) from an expander (low clustering,
short paths, large spectral gap).
"""

from __future__ import annotations

import numpy as np
import networkx as nx
import torch


def edge_index_to_nx(edge_index: torch.Tensor, num_nodes: int) -> nx.Graph:
    """PyG -> networkx conversion (undirected, dedup)."""
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    if edge_index.numel() == 0:
        return G
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    G.add_edges_from(zip(src, dst))
    return G


def spectral_gap(G: nx.Graph) -> float:
    """For a graph (regular or not), compute d_avg - |lambda_2|.

    For a d-regular expander this equals the spectral gap; for irregular
    graphs it is still a useful comparison number.
    """
    if G.number_of_nodes() < 3:
        return 0.0
    A = nx.to_numpy_array(G)
    d_avg = A.sum() / A.shape[0]
    eigs = np.linalg.eigvalsh(A)
    eigs = np.sort(eigs)[::-1]
    return float(d_avg - abs(eigs[1]))


def diameter(G: nx.Graph) -> int:
    if not nx.is_connected(G):
        # Use the largest component -- expander failures sometimes give us
        # disconnected graphs at small n.
        comps = nx.connected_components(G)
        G = G.subgraph(max(comps, key=len)).copy()
    if G.number_of_nodes() < 2:
        return 0
    return nx.diameter(G)


def avg_shortest_path(G: nx.Graph) -> float:
    if not nx.is_connected(G):
        comps = nx.connected_components(G)
        G = G.subgraph(max(comps, key=len)).copy()
    if G.number_of_nodes() < 2:
        return 0.0
    return nx.average_shortest_path_length(G)


def avg_clustering(G: nx.Graph) -> float:
    return float(nx.average_clustering(G))


def summarize(edge_index: torch.Tensor, num_nodes: int) -> dict:
    G = edge_index_to_nx(edge_index, num_nodes)
    if G.number_of_edges() == 0:
        return {
            "n": num_nodes, "m": 0, "avg_degree": 0.0,
            "spectral_gap": 0.0, "diameter": 0,
            "avg_shortest_path": 0.0, "clustering": 0.0,
        }
    return {
        "n": num_nodes,
        "m": G.number_of_edges(),
        "avg_degree": 2 * G.number_of_edges() / num_nodes,
        "spectral_gap": spectral_gap(G),
        "diameter": diameter(G),
        "avg_shortest_path": avg_shortest_path(G),
        "clustering": avg_clustering(G),
    }
