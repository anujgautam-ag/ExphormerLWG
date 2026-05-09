"""
Run every experiment in the paper-comparison sweep.

This is the meta-script we point at when we want to reproduce every
number in the report and presentation. It iterates through the YAML
configs in the three subdirs (baseline, dynamic_rewiring,
topology_comparison) and trains each one with multiple seeds, dumping
results to CSV.

Usage:
    python scripts/run_all.py                # all datasets, default seeds
    python scripts/run_all.py --datasets MNIST CIFAR10
    python scripts/run_all.py --seeds 0 1 2 --epochs 30
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.train import main as train_main   # noqa: E402


GROUPS = {
    "baseline":            REPO_ROOT / "configs/baseline",
    "dynamic_rewiring":    REPO_ROOT / "configs/dynamic_rewiring",
    "topology_comparison": REPO_ROOT / "configs/topology_comparison",
}


def configs_for(group: str, dataset_filter: list[str] | None) -> list[Path]:
    out = []
    for p in sorted(GROUPS[group].glob("*.yaml")):
        if dataset_filter is None or any(
            d.lower() in p.stem.lower() for d in dataset_filter
        ):
            out.append(p)
    return out


def run_one(cfg_path: Path, seed: int, epochs: int | None):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = seed
    if epochs is not None:
        cfg["train"]["epochs"] = epochs
    run_name = f"{cfg.get('run_name', cfg_path.stem)}__seed{seed}"
    print("\n" + "=" * 72)
    print(f"  RUNNING  {run_name}")
    print("=" * 72)
    return train_main(cfg, run_name=run_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+",
                        default=list(GROUPS.keys()),
                        choices=list(GROUPS.keys()))
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="filter configs by dataset substring "
                             "(e.g. CIFAR10 MNIST)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=None,
                        help="override train.epochs from the YAML")
    args = parser.parse_args()

    cfgs = []
    for g in args.groups:
        cfgs.extend([(g, p) for p in configs_for(g, args.datasets)])

    print(f"[plan] {len(cfgs)} configs x {len(args.seeds)} seeds = "
          f"{len(cfgs) * len(args.seeds)} runs")

    for group, p in cfgs:
        for s in args.seeds:
            try:
                run_one(p, seed=s, epochs=args.epochs)
            except Exception as e:
                print(f"[ERROR] {p.name} seed={s} -> {e}")


if __name__ == "__main__":
    main()
