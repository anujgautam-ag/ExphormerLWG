"""
Small grab-bag of utilities shared between train & eval scripts.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Make a single run reproducible (modulo CUDA non-determinism)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Multi-class top-1 accuracy."""
    pred = logits.argmax(dim=-1)
    return (pred == y).float().mean().item()


def macro_f1(logits: torch.Tensor, y: torch.Tensor, num_classes: int) -> float:
    """Macro-F1 score (no sklearn dep). Used for inductive node-class tasks."""
    pred = logits.argmax(dim=-1)
    f1s = []
    for c in range(num_classes):
        tp = ((pred == c) & (y == c)).sum().item()
        fp = ((pred == c) & (y != c)).sum().item()
        fn = ((pred != c) & (y == c)).sum().item()
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0)
            continue
        p = tp / (tp + fp)
        r = tp / (tp + fn)
        f1s.append(0.0 if (p + r) == 0 else 2 * p * r / (p + r))
    return float(np.mean(f1s))


def save_results_row(path: str, row: dict) -> None:
    """Append a CSV row -- creating the file with a header if needed."""
    import csv
    write_header = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
