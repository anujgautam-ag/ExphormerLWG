"""Receptive field expansion: static vs dynamic rewiring.
Pure networkx + numpy implementation.
"""
import csv, os
import numpy as np
import networkx as nx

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

def reachable(base, n, layers):
    """For each node v, size of BFS ball after len(layers) steps,
    where step t can use edges from base or layers[t]."""
    sizes = []
    for v in range(n):
        frontier = {v}
        seen = {v}
        for L in layers:
            new_f = set()
            for u in frontier:
                if u in base: new_f |= set(base.neighbors(u))
                if u in L:    new_f |= set(L.neighbors(u))
            new_f -= seen
            seen |= new_f
            frontier = new_f
            if not frontier: break
        sizes.append(len(seen))
    return sizes

def main():
    n, base_deg, ovl_deg, max_layers, repeats = 2000, 2, 3, 7, 5
    rng = np.random.default_rng(0)
    rows = []
    for trial in range(repeats):
        base = nx.connected_watts_strogatz_graph(n, base_deg, 0.05,
                                                  seed=int(rng.integers(1e6)))
        E_static = expander(n, ovl_deg, seed=int(rng.integers(1e6)))
        for k in range(1, max_layers + 1):
            ss = reachable(base, n, [E_static] * k)
            dyn_layers = [expander(n, ovl_deg, seed=int(rng.integers(1e6)))
                          for _ in range(k)]
            sd = reachable(base, n, dyn_layers)
            row = {
                "trial": trial, "k_layers": k,
                "static_mean_rf":  float(np.mean(ss)) / n,
                "dynamic_mean_rf": float(np.mean(sd)) / n,
                "lift": (float(np.mean(sd)) - float(np.mean(ss))) / n,
            }
            rows.append(row)
            print(f"trial={trial} k={k}  static={row['static_mean_rf']:.3f}  "
                  f"dynamic={row['dynamic_mean_rf']:.3f}  lift={row['lift']:+.3f}")
    os.makedirs("results", exist_ok=True)
    with open("results/receptive_field.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("[ok] results/receptive_field.csv")

if __name__ == "__main__":
    main()
