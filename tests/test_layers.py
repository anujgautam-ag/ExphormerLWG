"""
Smoke tests for ExphormerLayer + DynamicExphormerLayer.

These do *not* require a GPU. We synthesize a tiny 2-graph batch and
make sure forward() runs without shape errors and that gradients flow.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch_geometric.data import Data, Batch

from exphormer.layer import ExphormerLayer, DynamicExphormerLayer
from exphormer.transform import ExphormerTransform


def _make_batch(hidden_dim: int = 16):
    g1 = Data(
        x=torch.randn(8, hidden_dim),
        edge_index=torch.tensor([[0, 1, 2, 3, 4, 5, 6],
                                 [1, 2, 3, 4, 5, 6, 7]]),
    )
    g1.num_nodes = 8
    g2 = Data(
        x=torch.randn(6, hidden_dim),
        edge_index=torch.tensor([[0, 1, 2, 3, 4],
                                 [1, 2, 3, 4, 5]]),
    )
    g2.num_nodes = 6
    transform = ExphormerTransform(topology="expander", degree=4,
                                   num_virtual_nodes=1, seed=0)
    g1 = transform(g1)
    g2 = transform(g2)
    return Batch.from_data_list([g1, g2])


def test_static_layer_forward():
    batch = _make_batch(hidden_dim=16)
    layer = ExphormerLayer(hidden_dim=16, num_heads=2)
    out = layer(batch)
    assert out.x.shape == (14, 16), f"got {out.x.shape}"


def test_static_layer_backward():
    batch = _make_batch(hidden_dim=16)
    layer = ExphormerLayer(hidden_dim=16, num_heads=2)
    out = layer(batch)
    out.x.sum().backward()
    grads = [p.grad is not None and p.grad.abs().sum() > 0
             for p in layer.parameters()]
    assert any(grads), "no gradient flowed"


def test_dynamic_layer_forward():
    batch = _make_batch(hidden_dim=16)
    layer = DynamicExphormerLayer(hidden_dim=16, num_heads=2,
                                  topology="expander", degree=4)
    out = layer(batch)
    assert out.x.shape == (14, 16)


def test_dynamic_layer_resamples():
    """Confirm that two consecutive forward passes use *different* overlays."""
    batch = _make_batch(hidden_dim=16)
    layer = DynamicExphormerLayer(hidden_dim=16, num_heads=2,
                                  topology="expander", degree=4,
                                  regenerate_every=1)
    n = batch.x.size(0)
    layer._sample_overlay(n, batch.x.device)
    a = layer._cache[n].clone()
    layer._sample_overlay(n, batch.x.device)
    b = layer._cache[n].clone()
    # They COULD be equal in pathological cases; require at least
    # *one* differing edge across the two samples.
    assert not torch.equal(a, b), "dynamic layer didn't resample"


def test_dynamic_layer_with_small_world():
    batch = _make_batch(hidden_dim=16)
    layer = DynamicExphormerLayer(
        hidden_dim=16, num_heads=2,
        topology="small_world", degree=4,
        topology_kwargs={"rewire_prob": 0.3},
    )
    out = layer(batch)
    assert out.x.shape == (14, 16)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS  {name}")
            except AssertionError as e:
                print(f"  FAIL  {name}: {e}")
            except Exception as e:
                print(f"  ERR   {name}: {type(e).__name__}: {e}")
