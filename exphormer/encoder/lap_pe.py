"""
Lightweight Laplacian positional encoding (LapPE).

For each graph we compute the k smallest non-zero eigenvectors of the
normalized Laplacian and concatenate them as node features. We sign-flip
randomly during training as a standard trick.

This is a simplified version of what the original GraphGPS does. It is
enough for the small benchmarks we evaluate on.
"""

import numpy as np
import torch
from torch_geometric.utils import to_scipy_sparse_matrix
import scipy.sparse as sp


def add_lap_pe(data, k: int = 8):
    """Mutates `data` to attach `data.pe` of shape [N, k]."""
    n = data.num_nodes
    if n is None:
        n = data.x.size(0)

    if n <= 1:
        data.pe = torch.zeros(n, k, dtype=torch.float)
        return data

    A = to_scipy_sparse_matrix(data.edge_index, num_nodes=n).astype(float)
    A = (A + A.T) / 2.0
    deg = np.array(A.sum(axis=1)).flatten()
    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D_inv_sqrt = sp.diags(deg_inv_sqrt)
    L = sp.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt

    try:
        # Symmetric eigsh; we ask for k+1 because the smallest is ~0.
        if n <= k + 2:
            eigvals, eigvecs = np.linalg.eigh(L.toarray())
        else:
            from scipy.sparse.linalg import eigsh
            eigvals, eigvecs = eigsh(L, k=k + 1, which="SM")
            order = np.argsort(eigvals)
            eigvecs = eigvecs[:, order]
    except Exception:
        eigvecs = np.zeros((n, k + 1))

    # Drop the first (zero-eigenvalue) component, take next k.
    pe = eigvecs[:, 1:k + 1]
    if pe.shape[1] < k:
        pe = np.concatenate([pe, np.zeros((n, k - pe.shape[1]))], axis=1)

    data.pe = torch.tensor(pe, dtype=torch.float)
    return data
