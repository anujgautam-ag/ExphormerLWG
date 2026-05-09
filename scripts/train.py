"""
Train a single Exphormer model.

Usage:
    python scripts/train.py --config configs/baseline/cifar10_static.yaml
    python scripts/train.py --config configs/dynamic_rewiring/cifar10_dynamic.yaml
    python scripts/train.py --config configs/topology_comparison/small_world.yaml

The script is dataset-aware: a `dataset.name` field in the config picks
which torch_geometric.datasets loader to use. We support a small but
representative slice (CIFAR10, MNIST, PATTERN, CLUSTER, ENZYMES, PROTEINS)
to keep the course-project compute budget manageable; extending it to the
larger ogbn-arxiv / LRGB datasets is a one-liner.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader

from exphormer.network import ExphormerModel
from exphormer.transform import ExphormerTransform
from exphormer.encoder import add_lap_pe
from exphormer.utils import (
    seed_everything, count_parameters, get_device,
    accuracy, save_results_row,
)


# --------------------------------------------------------------- #
#  Dataset registry                                               #
# --------------------------------------------------------------- #
def _gnn_benchmark(name: str, root: str, transform):
    """Loader for the Benchmarking GNNs collection (GNNBenchmarkDataset)."""
    from torch_geometric.datasets import GNNBenchmarkDataset
    train = GNNBenchmarkDataset(root, name=name, split="train",
                                pre_transform=transform)
    val   = GNNBenchmarkDataset(root, name=name, split="val",
                                pre_transform=transform)
    test  = GNNBenchmarkDataset(root, name=name, split="test",
                                pre_transform=transform)
    return train, val, test


def _tu_dataset(name: str, root: str, transform):
    """TUDataset loader with a deterministic 80/10/10 split."""
    from torch_geometric.datasets import TUDataset
    ds = TUDataset(root, name=name, pre_transform=transform).shuffle()
    n = len(ds)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    return ds[:n_train], ds[n_train:n_train + n_val], ds[n_train + n_val:]


DATASET_REGISTRY = {
    "CIFAR10":  ("gnn_benchmark", "CIFAR10"),
    "MNIST":    ("gnn_benchmark", "MNIST"),
    "PATTERN":  ("gnn_benchmark", "PATTERN"),
    "CLUSTER":  ("gnn_benchmark", "CLUSTER"),
    "ENZYMES":  ("tu_dataset",    "ENZYMES"),
    "PROTEINS": ("tu_dataset",    "PROTEINS"),
}


def load_dataset(cfg, transform):
    name = cfg["dataset"]["name"]
    root = cfg["dataset"].get("root", f"./data/{name}")
    # Env-var override -- handy on read-only mounts (Kaggle, Colab, etc).
    # Set DATA_ROOT=/kaggle/working/data and we'll use $DATA_ROOT/CIFAR10 etc.
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        root = os.path.join(env_root, name)
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {name}")
    kind, real_name = DATASET_REGISTRY[name]
    Path(root).mkdir(parents=True, exist_ok=True)

    add_pe = cfg["model"].get("pe_dim", 0) > 0
    pe_dim = cfg["model"].get("pe_dim", 0)

    def combined_transform(d):
        d = transform(d)
        if add_pe:
            d = add_lap_pe(d, k=pe_dim)
        return d

    if kind == "gnn_benchmark":
        return _gnn_benchmark(real_name, root, combined_transform)
    return _tu_dataset(real_name, root, combined_transform)


# --------------------------------------------------------------- #
#  Train / eval loops                                             #
# --------------------------------------------------------------- #
def train_one_epoch(model, loader, optimizer, device, task: str):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch)
        if task == "graph":
            y = batch.y.view(-1).long()
        else:
            y = batch.y.long()
        loss = F.cross_entropy(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.item()) * y.size(0)
        total_correct += (out.argmax(-1) == y).sum().item()
        total += y.size(0)
    return total_loss / max(total, 1), total_correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, device, task: str):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        if task == "graph":
            y = batch.y.view(-1).long()
        else:
            y = batch.y.long()
        loss = F.cross_entropy(out, y)
        total_loss += float(loss.item()) * y.size(0)
        total_correct += (out.argmax(-1) == y).sum().item()
        total += y.size(0)
    return total_loss / max(total, 1), total_correct / max(total, 1)


# --------------------------------------------------------------- #
#  Main                                                           #
# --------------------------------------------------------------- #
def main(cfg, run_name: str | None = None):
    seed_everything(cfg.get("seed", 0))
    device = get_device()
    print(f"[run] device={device}, config={cfg}")

    # 1. Build the data transform.
    t_cfg = cfg["transform"]
    transform = ExphormerTransform(
        topology=t_cfg.get("topology", "expander"),
        degree=t_cfg.get("expander_degree", 8),
        num_virtual_nodes=t_cfg.get("num_virtual_nodes", 1),
        seed=cfg.get("seed", 0),
        topology_kwargs=t_cfg.get("topology_kwargs", {}),
    )

    # 2. Load datasets.
    train_ds, val_ds, test_ds = load_dataset(cfg, transform)
    print(f"[data] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    bs = cfg["train"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=bs)
    test_loader  = DataLoader(test_ds, batch_size=bs)

    # 3. Build model.
    sample = train_ds[0]
    in_dim = sample.x.size(1)
    out_dim = cfg["model"]["out_dim"]
    pe_dim = cfg["model"].get("pe_dim", 0)

    model = ExphormerModel(
        in_dim=in_dim,
        hidden_dim=cfg["model"]["hidden_dim"],
        out_dim=out_dim,
        num_layers=cfg["model"]["num_layers"],
        num_heads=cfg["model"]["num_heads"],
        dropout=cfg["model"].get("dropout", 0.0),
        attn_dropout=cfg["model"].get("attn_dropout", 0.0),
        task=cfg["model"].get("task", "graph"),
        pool=cfg["model"].get("pool", "mean"),
        use_mpnn=cfg["model"].get("use_mpnn", True),
        dynamic=cfg["model"].get("dynamic", False),
        topology=cfg["model"].get("topology",
                                  cfg["transform"].get("topology", "expander")),
        expander_degree=cfg["model"].get("expander_degree",
                                         cfg["transform"].get("expander_degree", 8)),
        regenerate_every=cfg["model"].get("regenerate_every", 1),
        topology_kwargs=cfg["model"].get("topology_kwargs", {}),
        pe_dim=pe_dim,
    ).to(device)

    n_params = count_parameters(model)
    print(f"[model] params={n_params:,}")

    # 4. Optimizer + scheduler.
    optimizer = AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"].get("weight_decay", 0.0),
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=cfg["train"]["epochs"],
        eta_min=cfg["train"].get("min_lr", 1e-6),
    )

    # 5. Training loop.
    task = cfg["model"].get("task", "graph")
    best_val_acc, best_test_acc = 0.0, 0.0
    epoch_times = []

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader,
                                                optimizer, device, task)
        val_loss, val_acc     = evaluate(model, val_loader, device, task)
        test_loss, test_acc   = evaluate(model, test_loader, device, task)
        scheduler.step()
        dt = time.time() - t0
        epoch_times.append(dt)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_test_acc = test_acc

        print(
            f"[epoch {epoch:3d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_acc={val_acc:.4f} test_acc={test_acc:.4f} | "
            f"best_test={best_test_acc:.4f} | dt={dt:.1f}s "
            f"{'*' if improved else ''}"
        )

    # 6. Save final results.
    out_path = cfg.get("results_path", "results/results.csv")
    # Env-var override (read-only-mount safety, same idea as DATA_ROOT).
    env_results_dir = os.environ.get("RESULTS_DIR")
    if env_results_dir:
        out_path = os.path.join(env_results_dir, os.path.basename(out_path))
    Path(os.path.dirname(out_path) or ".").mkdir(parents=True, exist_ok=True)
    save_results_row(out_path, {
        "run_name":          run_name or cfg.get("run_name", "unnamed"),
        "dataset":           cfg["dataset"]["name"],
        "topology":          cfg["transform"].get("topology", "expander"),
        "dynamic":           cfg["model"].get("dynamic", False),
        "num_layers":        cfg["model"]["num_layers"],
        "hidden_dim":        cfg["model"]["hidden_dim"],
        "num_params":        n_params,
        "best_val_acc":      round(best_val_acc, 4),
        "best_test_acc":     round(best_test_acc, 4),
        "avg_epoch_seconds": round(sum(epoch_times) / len(epoch_times), 2),
        "epochs":            cfg["train"]["epochs"],
        "seed":              cfg.get("seed", 0),
    })
    print(f"[done] best_test={best_test_acc:.4f}; appended to {out_path}")
    return best_test_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--run-name", default=None, type=str)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, run_name=args.run_name)
