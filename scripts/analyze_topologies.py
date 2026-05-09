"""
Compare structural properties of every topology we plug into Exphormer.

This generates the table that motivates the topology-comparison ablation.
For each (topology, n) we sample several graphs with the same average
degree and average their:

    - spectral gap
    - diameter
    - average shortest-path length
    - clustering coefficient

The output (results/topology_analysis.csv) is what powers the
"Why these topologies?" slide of the presentation and the figure in
the report.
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
from exphormer.transform import make_topology              # noqa: E402
from exphormer.utils.spectral import summarize             # noqa: E402


TOPOLOGIES = ["expander", "small_world", "scale_free", "erdos_renyi"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[64, 128, 256, 512])
    parser.add_argument("--degree", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=str,
                        default="results/topology_analysis.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []

    for n in args.sizes:
        for topo in TOPOLOGIES:
            samples = []
            for r in range(args.repeats):
                kw = {"rewire_prob": 0.2} if topo == "small_world" else {}
                ei = make_topology(topology=topo, num_nodes=n,
                                   degree=args.degree, seed=r, **kw)
                samples.append(summarize(ei, n))
            agg = {k: float(np.mean([s[k] for s in samples]))
                   for k in samples[0]}
            row = {"topology": topo, **agg}
            rows.append(row)
            print(
                f"[n={n:4d}] {topo:12s}: "
                f"spec_gap={agg['spectral_gap']:.3f}  "
                f"diam={agg['diameter']:5.2f}  "
                f"avg_sp={agg['avg_shortest_path']:.3f}  "
                f"clust={agg['clustering']:.3f}  "
                f"m={agg['m']:.0f}"
            )

    fieldnames = list(rows[0].keys())
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
