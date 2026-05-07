"""
Empirically validate the central claim of Pitch A:

    "Resampling the expander every layer makes each node's k-hop
     receptive field grow faster than reusing the same expander k
     times."

We don't need a trained model for this -- it's a purely topological
question. For a fixed graph G we:

    1. Pick a static expander E*; compute, for every node v, the size
       of the BFS ball of radius k in (G ∪ E*).  We average over v.

    2. For DYNAMIC, sample k *independent* expanders E_1, ..., E_k.
       The receptive field of v after k layers is the set of nodes
       reachable in <= k hops where the ith hop must use an edge of
       (G ∪ E_i).  This is the layer-wise rewiring scheme.

We sweep k = 1..6 and report mean receptive-field size as a fraction
of n.  The dynamic curve climbs faster -- exactly the slide we want.

Output: results/receptive_field.csv (powers a key plot in the report).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np                                          # noqa: E402
import networkx as nx                                       # noqa: E402

from exphormer.transform import make_topology              # noqa: E402


def reachable_dynamic(base: nx.Graph, n: int, layers: list[nx.Graph]):
    """At step t, expand frontier through edges of (base ∪ layers[t]).

    Returns: per-node size of BFS ball after `len(layers)` steps.
    """
    sizes = []
    for v in range(n):
        frontier = {v}
        seen = {v}
        for L in layers:
            new_frontier = set()
            for u in frontier:
                # neighbors via base graph or this layer's overlay
                if u in base:
                    new_frontier |= set(base.neighbors(u))
                if u in L:
                    new_frontier |= set(L.neighbors(u))
            new_frontier -= seen
            seen |= new_frontier
            frontier = new_frontier
            if not frontier:
                break
        sizes.append(len(seen))
    return sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--base-degree", type=int, default=4,
                        help="degree of the underlying input graph")
    parser.add_argument("--overlay-degree", type=int, default=6,
                        help="degree of the overlay (expander/etc)")
    parser.add_argument("--max-layers", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=str,
                        default="results/receptive_field.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = np.random.default_rng(0)

    rows = []
    for trial in range(args.repeats):
        # Underlying graph: small-world ring lattice, like a typical
        # benchmark dataset (locality + structure).
        base = nx.connected_watts_strogatz_graph(
            n=args.n, k=args.base_degree, p=0.05,
            seed=int(rng.integers(1e6)),
        )

        # STATIC: one expander reused for every layer.
        ei_static = make_topology(
            "expander", args.n, args.overlay_degree,
            seed=int(rng.integers(1e6)),
        )
        E_static = nx.Graph()
        E_static.add_nodes_from(range(args.n))
        E_static.add_edges_from(zip(*ei_static.tolist()))

        for k in range(1, args.max_layers + 1):
            static_sizes = reachable_dynamic(base, args.n, [E_static] * k)

            dyn_layers = []
            for _ in range(k):
                ei = make_topology(
                    "expander", args.n, args.overlay_degree,
                    seed=int(rng.integers(1e6)),
                )
                G = nx.Graph()
                G.add_nodes_from(range(args.n))
                G.add_edges_from(zip(*ei.tolist()))
                dyn_layers.append(G)
            dyn_sizes = reachable_dynamic(base, args.n, dyn_layers)

            rows.append({
                "trial": trial,
                "k_layers": k,
                "static_mean_rf":  float(np.mean(static_sizes)) / args.n,
                "dynamic_mean_rf": float(np.mean(dyn_sizes)) / args.n,
                "lift": (float(np.mean(dyn_sizes)) - float(np.mean(static_sizes))) / args.n,
            })
            print(
                f"trial={trial}  k={k}  "
                f"static={rows[-1]['static_mean_rf']:.3f}  "
                f"dynamic={rows[-1]['dynamic_mean_rf']:.3f}  "
                f"lift={rows[-1]['lift']:+.3f}"
            )

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
