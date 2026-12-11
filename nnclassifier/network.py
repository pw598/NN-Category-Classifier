"""The network: an EmbeddingBag first layer over sparse count/TF-IDF rows.

    CSR row (feature indices, values)
      -> SparseLinear: EmbeddingBag(mode="sum", per_sample_weights=values) + bias
         == x @ W + b, evaluated only at the non-zeros
      -> BatchNorm -> ReLU -> Dropout
      -> [Linear -> BatchNorm -> ReLU -> Dropout] for each further hidden width
      -> one Linear head per hierarchy level (classes = path prefixes)

This is the old repo's MultiHeadSparseInputMLP. With sparse_grad=True the
EmbeddingBag table (nearly all the parameters) gets sparse gradients and is
trained with SparseAdam; everything else uses AdamW.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .bootstrap import ensure_torch

torch = ensure_torch()
nn = torch.nn


class SparseLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, sparse: bool = False,
                 feature_dropout: float = 0.0):
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.sparse = bool(sparse)
        self.feature_dropout = float(feature_dropout)
        self.weight = nn.EmbeddingBag(self.in_features, self.out_features, mode="sum", sparse=self.sparse)
        self.bias = nn.Parameter(torch.zeros(self.out_features))

    def forward(self, indices, offsets, values):
        if self.training and self.feature_dropout > 0.0:
            keep = (torch.rand_like(values) >= self.feature_dropout).to(values.dtype)
            values = values * keep / (1.0 - self.feature_dropout)
        return self.weight(indices, offsets, per_sample_weights=values) + self.bias

    def sparse_parameters(self) -> List[nn.Parameter]:
        return [self.weight.weight] if self.sparse else []


class SparseInputMLP(nn.Module):
    """Sparse first layer, shared trunk, one head per level."""

    def __init__(self, input_dim: int, n_classes_per_level: Sequence[int],
                 hidden_dims: Sequence[int] = (512, 256), dropout: float = 0.2,
                 sparse_grad: bool = True, feature_dropout: float = 0.0):
        super().__init__()
        hidden_dims = [int(h) for h in hidden_dims]
        if not hidden_dims:
            raise ValueError("hidden_dims needs at least one layer")
        self._kwargs = dict(input_dim=int(input_dim), n_classes_per_level=[int(n) for n in n_classes_per_level],
                            hidden_dims=hidden_dims, dropout=float(dropout), sparse_grad=bool(sparse_grad),
                            feature_dropout=float(feature_dropout))
        self.first = SparseLinear(input_dim, hidden_dims[0], sparse=sparse_grad, feature_dropout=feature_dropout)
        self.first_norm = nn.BatchNorm1d(hidden_dims[0])
        self.first_act = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))
        layers, prev = [], hidden_dims[0]
        for h in hidden_dims[1:]:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.rest = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(prev, int(n)) for n in n_classes_per_level])

    def forward(self, x):
        indices, offsets, values = x
        h = self.first_act(self.first_norm(self.first(indices, offsets, values)))
        h = self.rest(h)
        return [head(h) for head in self.heads]

    def sparse_parameters(self) -> List[nn.Parameter]:
        return self.first.sparse_parameters()

    def init_kwargs(self) -> Dict:
        return dict(self._kwargs)


def csr_batch(X, rows: np.ndarray, device) -> Tuple:
    """EmbeddingBag inputs for the given rows of a CSR matrix.

    indices = the rows' column indices, offsets = where each row starts,
    values = the counts/TF-IDF weights (per_sample_weights). An empty row
    repeats an offset, which EmbeddingBag turns into a zero bag.
    """
    block = X[rows]
    indices = torch.from_numpy(block.indices.astype(np.int64, copy=False)).to(device)
    offsets = torch.from_numpy(block.indptr[:-1].astype(np.int64, copy=False)).to(device)
    values = torch.from_numpy(block.data.astype(np.float32, copy=False)).to(device)
    return indices, offsets, values


def iter_batches(n_rows: int, batch_size: int, shuffle: bool, seed: int,
                 no_singletons: bool = False) -> Iterator[np.ndarray]:
    """Row-index batches. The permutation depends only on `seed`, so a resumed
    run replays exactly the epoch order an uninterrupted run would have used.

    no_singletons: fold a final 1-row batch into the one before it (BatchNorm
    cannot train on a single row).
    """
    order = np.random.default_rng(seed).permutation(n_rows) if shuffle else np.arange(n_rows)
    starts = list(range(0, n_rows, batch_size))
    if no_singletons and len(starts) > 1 and n_rows - starts[-1] == 1:
        starts.pop()
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else n_rows
        yield order[s:e]


def sparse_grad_is_supported() -> Tuple[bool, str]:
    """Whether this torch build gives sparse gradients for EmbeddingBag with per_sample_weights."""
    try:
        bag = nn.EmbeddingBag(10, 4, mode="sum", sparse=True)
        out = bag(torch.tensor([1, 2, 3]), torch.tensor([0, 2]), per_sample_weights=torch.ones(3))
        out.sum().backward()
        ok = bag.weight.grad is not None and bag.weight.grad.is_sparse
        return ok, "" if ok else "gradient was not sparse"
    except Exception as exc:  # pragma: no cover
        return False, str(exc)


def resolve_device(device: Optional[str] = "auto"):
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
