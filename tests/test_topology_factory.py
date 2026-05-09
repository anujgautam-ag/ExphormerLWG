"""
Tests for topology generators -- shape, degree budget, reproducibility.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from exphormer.transform import (
    make_topology, generate_expander_edges, generate_small_world_edges,
    generate_scale_free_edges, generate_erdos_renyi_edges,
)


def test_expander_basic():
    ei = generate_expander_edges(num_nodes=64, degree=8, seed=0)
    assert ei.shape[0] == 2
    assert ei.dtype == torch.long
    assert ei.numel() > 0
    # Average degree should be roughly the requested d.
    avg_deg = ei.size(1) / 64
    assert 6.0 < avg_deg < 12.0, f"avg_deg={avg_deg}"


def test_expander_undirected():
    ei = generate_expander_edges(num_nodes=32, degree=6, seed=1)
    edges = set(map(tuple, ei.t().tolist()))
    for u, v in list(edges):
        assert (v, u) in edges, "expander must be undirected"


def test_expander_no_self_loops():
    ei = generate_expander_edges(num_nodes=32, degree=6, seed=2)
    src, dst = ei[0].tolist(), ei[1].tolist()
    for u, v in zip(src, dst):
        assert u != v, "self-loops should be removed"


def test_expander_seed_reproducible():
    a = generate_expander_edges(num_nodes=50, degree=8, seed=42)
    b = generate_expander_edges(num_nodes=50, degree=8, seed=42)
    assert torch.equal(a, b)


def test_small_world():
    ei = generate_small_world_edges(num_nodes=64, degree=6,
                                    rewire_prob=0.2, seed=0)
    assert ei.shape[0] == 2 and ei.numel() > 0


def test_scale_free():
    ei = generate_scale_free_edges(num_nodes=64, degree=6, seed=0)
    assert ei.shape[0] == 2 and ei.numel() > 0


def test_erdos_renyi():
    ei = generate_erdos_renyi_edges(num_nodes=64, degree=6, seed=0)
    assert ei.shape[0] == 2


def test_factory_dispatch():
    for topo in ["expander", "small_world", "scale_free", "erdos_renyi"]:
        ei = make_topology(topology=topo, num_nodes=40, degree=6, seed=0)
        assert ei.shape[0] == 2, f"topology {topo} returned wrong shape"


def test_factory_unknown():
    try:
        make_topology(topology="garbage", num_nodes=10, degree=4, seed=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError on unknown topology")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS  {name}")
            except AssertionError as e:
                print(f"  FAIL  {name}: {e}")
            except Exception as e:
                print(f"  ERR   {name}: {e}")
