"""Standalone analyzer using only networkx + numpy + scipy.

Mirrors scripts/analyze_topologies.py but doesn't import torch.
Produces the same CSV at the same path.
"""
import csv, math, os
import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh
import scipy.sparse as sp

def expander(n, d, seed):
    rng = np.random.default_rng(seed)
    if d % 2 == 1: d += 1
    edges = set()
    for _ in range(d // 2):
        perm = rng.permutation(n)
        for i in range(n):
            j = int(perm[i])
            if i == j: continue
            edges.add((min(i,j), max(i,j)))
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    return G

def small_world(n, d, seed): return nx.connected_watts_strogatz_graph(n, d, 0.2, seed=seed)
def scale_free(n, d, seed):  return nx.barabasi_albert_graph(n, max(1, d//2), seed=seed)
def er(n, d, seed):          return nx.erdos_renyi_graph(n, d/(n-1) if n>1 else 0, seed=seed)

GENS = {"expander": expander, "small_world": small_world,
        "scale_free": scale_free, "erdos_renyi": er}

def summarize(G):
    if G.number_of_nodes() < 2 or G.number_of_edges() == 0:
        return {"n": G.number_of_nodes(), "m": 0, "avg_degree": 0,
                "spectral_gap": 0, "diameter": 0,
                "avg_shortest_path": 0, "clustering": 0}
    A = nx.to_numpy_array(G)
    d_avg = A.sum() / A.shape[0]
    eigs = sorted(np.linalg.eigvalsh(A), reverse=True)
    spectral_gap = float(d_avg - abs(eigs[1]))
    if not nx.is_connected(G):
        comp = max(nx.connected_components(G), key=len)
        Gc = G.subgraph(comp).copy()
    else:
        Gc = G
    return {"n": G.number_of_nodes(), "m": G.number_of_edges(),
            "avg_degree": 2 * G.number_of_edges() / G.number_of_nodes(),
            "spectral_gap": spectral_gap,
            "diameter": int(nx.diameter(Gc)),
            "avg_shortest_path": float(nx.average_shortest_path_length(Gc)),
            "clustering": float(nx.average_clustering(G))}

def main():
    sizes = [64, 128, 256, 512]
    degree, repeats = 8, 5
    out_path = "results/topology_analysis.csv"
    os.makedirs("results", exist_ok=True)
    rows = []
    for n in sizes:
        for topo, gen in GENS.items():
            ss = []
            for r in range(repeats):
                G = gen(n, degree, seed=r)
                ss.append(summarize(G))
            agg = {k: float(np.mean([s[k] for s in ss])) for k in ss[0]}
            row = {"topology": topo, **agg}
            rows.append(row)
            print(f"[n={n:4d}] {topo:12s} spec_gap={agg['spectral_gap']:.3f} "
                  f"diam={agg['diameter']:5.2f} sp={agg['avg_shortest_path']:.3f} "
                  f"clust={agg['clustering']:.3f}")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n[ok] wrote {out_path}")

if __name__ == "__main__":
    main()
