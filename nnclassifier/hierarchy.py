"""The category hierarchy: class encoding, valid paths, and path scoring.

Classes at every level are *path prefixes* (parent + label), exactly as in the
NB repo, so a name repeated under two parents is never merged, and only paths
seen in training can be predicted. The network has one output head per level
whose classes are these prefixes.

Path scores from the heads' raw (uncalibrated) logits, per prediction_mode:

    independent  log P(path) = sum_d log softmax(head_d)[prefix_d]
                 (each head normalised over all of its classes; a raw product
                 that sums to less than 1 over the valid paths)
    conditional  log P(path) = sum_d log softmax_over_siblings(head_d)[prefix_d]
                 (each head renormalised among the children of the parent on
                 the path: the chain rule; sums to 1 over the valid paths)
    flattened    log P(path) = log softmax(deepest head)[path]
                 (the deepest head alone; levels above follow from the only
                 valid path; sums to 1)

Confidence and margin per depth are defined exactly as in the NB repo:
    L{d} Confidence  summed score of every valid path sharing the predicted
                     path's first d levels
    L{d} Margin      that confidence minus the best competing depth-d prefix
This module is numpy-only (no torch), so it can be tested anywhere.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

PREDICTION_MODES = ("independent", "conditional", "flattened")


def _log_softmax(s: np.ndarray) -> np.ndarray:
    m = s.max(axis=1, keepdims=True)
    m[~np.isfinite(m)] = 0.0
    z = s - m
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def _segmented_log_softmax(s: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """log-softmax within contiguous column blocks (sibling groups)."""
    m = np.maximum.reduceat(s, starts, axis=1)
    m[~np.isfinite(m)] = 0.0
    z = s - np.repeat(m, sizes, axis=1)
    lse = np.log(np.add.reduceat(np.exp(z), starts, axis=1))
    return z - np.repeat(lse, sizes, axis=1)


class PathIndex:
    """Prefix classes per level and the valid paths, built from training labels."""

    def __init__(self, level_columns: Sequence[str]):
        self.level_columns = list(level_columns)
        self.classes_: List[pd.DataFrame] = []   # per depth: columns parent (int), label (str)
        self.path_codes_: List[np.ndarray] = []  # per depth: prefix code of every valid path
        self._derived = None

    @property
    def n_levels(self) -> int:
        return len(self.level_columns)

    @property
    def n_paths(self) -> int:
        return len(self.classes_[-1])

    def n_classes(self) -> List[int]:
        return [len(c) for c in self.classes_]

    @property
    def classes_per_level(self) -> Dict[str, int]:
        return {c: len(k) for c, k in zip(self.level_columns, self.classes_)}

    # ------------------------------------------------------------------
    def fit(self, labels: pd.DataFrame) -> np.ndarray:
        """Build the index; returns the (n_rows, n_levels) class codes of `labels`."""
        lab = labels[self.level_columns].astype(str).reset_index(drop=True)
        parent = np.zeros(len(lab), dtype=np.int64)
        self.classes_, codes = [], []
        for col in self.level_columns:
            pairs = pd.DataFrame({"parent": parent, "label": lab[col].to_numpy()})
            uniq = (pairs.drop_duplicates()
                         .sort_values(["parent", "label"], kind="mergesort")
                         .reset_index(drop=True))
            uniq["code"] = np.arange(len(uniq), dtype=np.int64)
            c = pairs.merge(uniq, on=["parent", "label"], how="left")["code"].to_numpy()
            self.classes_.append(uniq[["parent", "label"]])
            codes.append(c)
            parent = c
        P = len(self.classes_[-1])
        pc = [None] * self.n_levels
        pc[-1] = np.arange(P, dtype=np.int64)
        for d in range(self.n_levels - 1, 0, -1):
            pc[d - 1] = self.classes_[d]["parent"].to_numpy()[pc[d]]
        self.path_codes_ = pc
        self._derived = None
        return np.column_stack(codes)

    def encode(self, labels: pd.DataFrame) -> np.ndarray:
        """Class codes of labels; -1 where the prefix was not seen in training
        (and at every deeper level, since its parent is then unknown)."""
        lab = labels[self.level_columns].astype(str).reset_index(drop=True)
        out = np.full((len(lab), self.n_levels), -1, dtype=np.int64)
        parent = np.zeros(len(lab), dtype=np.int64)
        for d, col in enumerate(self.level_columns):
            table = self.classes_[d].assign(code=np.arange(len(self.classes_[d])))
            lookup = {(int(p), str(l)): int(c) for p, l, c in table.itertuples(index=False)}
            c = np.array([lookup.get((int(p), l), -1) if p >= 0 else -1
                          for p, l in zip(parent, lab[col].to_numpy())], dtype=np.int64)
            out[:, d] = c
            parent = c
        return out

    # ------------------------------------------------------------------
    def _structure(self):
        if getattr(self, "_derived", None) is None:
            P = self.n_paths
            groups, masks = [], []
            for d in range(self.n_levels):
                parent = self.classes_[d]["parent"].to_numpy()
                starts = np.flatnonzero(np.r_[True, parent[1:] != parent[:-1]])
                sizes = np.diff(np.r_[starts, len(parent)])
                groups.append((starts, sizes))
                masks.append(sp.csr_matrix((np.ones(P), (np.arange(P), self.path_codes_[d])),
                                           shape=(P, len(parent))))
            labels = [self.classes_[d]["label"].to_numpy()[self.path_codes_[d]] for d in range(self.n_levels)]
            self._derived = {"groups": groups, "masks": masks, "path_labels": labels}
        return self._derived

    def valid_paths(self) -> pd.DataFrame:
        labels = self._structure()["path_labels"]
        return pd.DataFrame({c: labels[d] for d, c in enumerate(self.level_columns)})

    def joint_log(self, level_logits: Sequence[np.ndarray], mode: str) -> np.ndarray:
        """log score of every valid path (rows x n_paths) from per-level logits."""
        if mode not in PREDICTION_MODES:
            raise ValueError(f"prediction_mode must be one of {PREDICTION_MODES}")
        st = self._structure()
        if mode == "flattened":
            return _log_softmax(np.asarray(level_logits[-1], dtype=np.float64))
        joint = None
        for d, logits in enumerate(level_logits):
            z = np.asarray(logits, dtype=np.float64)
            if mode == "conditional":
                starts, sizes = st["groups"][d]
                lp = _segmented_log_softmax(z, starts, sizes)
            else:
                lp = _log_softmax(z)
            contrib = lp[:, self.path_codes_[d]]
            joint = contrib if joint is None else joint + contrib
        return joint

    def score(self, level_logits: Sequence[np.ndarray], mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(best path index, confidence n x L, margin n x L) for one batch of logits."""
        st = self._structure()
        joint = self.joint_log(level_logits, mode)
        n, L = joint.shape[0], self.n_levels
        best = joint.argmax(axis=1)
        scores = np.exp(joint)
        del joint
        conf = np.empty((n, L))
        margin = np.empty((n, L))
        rows = np.arange(n)
        for d in range(L):
            mass = np.ascontiguousarray(np.asarray(st["masks"][d].T @ scores.T).T)
            chosen = self.path_codes_[d][best]
            c = mass[rows, chosen]
            if mass.shape[1] > 1:
                mass[rows, chosen] = -np.inf
                other = mass.max(axis=1)
            else:
                other = np.zeros_like(c)
            conf[:, d] = c
            margin[:, d] = c - other
        return best, conf, margin

    def frame(self, best: np.ndarray, conf: np.ndarray, margin: np.ndarray) -> pd.DataFrame:
        """Predicted <level>, L{d} Confidence, L{d} Margin (same columns as the NB repo)."""
        labels = self._structure()["path_labels"]
        out = {}
        for d, col in enumerate(self.level_columns):
            out[f"Predicted {col}"] = labels[d][best]
        for d in range(self.n_levels):
            out[f"L{d + 1} Confidence"] = conf[:, d]
        for d in range(self.n_levels):
            out[f"L{d + 1} Margin"] = margin[:, d]
        return pd.DataFrame(out)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_derived"] = None
        return state
