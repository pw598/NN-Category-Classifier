"""NNClassifier: vectorizer + path index + EmbeddingBag network, with the same
interface as the NB repo's HierarchicalNB (predict_frame, input_quality), so
predict.py, crossval.py and the notebooks are shared between the two repos.

Confidences come straight from the heads' softmax, combined over the valid
paths by prediction_mode (see hierarchy.py). Nothing is calibrated.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import HyperParams
from .hierarchy import PathIndex
from .network import SparseInputMLP, resolve_device, torch
from .training import History, predict_logits, set_seed, train

DEFAULT_BATCH_SIZE = 2000


class NNClassifier:
    def __init__(self, level_columns: Sequence[str], hp: HyperParams, device: Optional[str] = "auto"):
        self.level_columns = list(level_columns)
        self.hp = hp
        self.device = resolve_device(device)
        self.vectorizer = None
        self.index: Optional[PathIndex] = None
        self.network: Optional[SparseInputMLP] = None
        self.history: Optional[History] = None
        self.fitted_ = False

    # -- fitting ------------------------------------------------------------
    def fit(self, train_texts: pd.Series, train_labels: pd.DataFrame,
            val_texts: Optional[pd.Series] = None, val_labels: Optional[pd.DataFrame] = None,
            checkpoint_dir: Optional[Path] = None, deadline: Optional[float] = None,
            checkpoint_every_seconds: float = 0.0, verbose: bool = True,
            on_epoch: Optional[Callable] = None) -> History:
        """Vectorize (fitted on the training rows only), build the label index from
        the training rows, and train with early stopping on the validation rows."""
        from .vectorizers import build_vectorizer

        hp = self.hp
        self.vectorizer = build_vectorizer(hp)
        X_tr = self.vectorizer.fit_transform(pd.Series(train_texts).fillna("").astype(str)).tocsr()
        self.index = PathIndex(self.level_columns)
        Y_tr = self.index.fit(train_labels)
        if val_texts is not None and len(val_texts):
            X_va = self.vectorizer.transform(pd.Series(val_texts).fillna("").astype(str)).tocsr()
            Y_va = self.index.encode(val_labels)
        else:
            X_va, Y_va = None, None
        if verbose:
            print(f"    {X_tr.shape[0]:,} training rows, {0 if X_va is None else X_va.shape[0]:,} validation rows, "
                  f"{X_tr.shape[1]:,} features, {self.index.n_paths:,} paths, "
                  f"classes per level {self.index.n_classes()}, device {self.device}")
        set_seed(hp.seed)  # identical initial weights on every run / resume
        self.network = SparseInputMLP(X_tr.shape[1], self.index.n_classes(), hp.hidden_dims, hp.dropout,
                                      sparse_grad=hp.sparse_grad, feature_dropout=hp.feature_dropout)
        self.history = train(self.network, X_tr, Y_tr, X_va, Y_va, hp, self.device,
                             checkpoint_dir=checkpoint_dir, deadline=deadline,
                             checkpoint_every_seconds=checkpoint_every_seconds,
                             verbose=verbose, on_epoch=on_epoch)
        self.fitted_ = self.history.completed
        return self.history

    def with_mode(self, prediction_mode: str) -> "NNClassifier":
        """Same trained network, different way of combining the heads (cheap)."""
        new = copy.copy(self)
        new.hp = HyperParams.from_dict({**self.hp.to_dict(), "prediction_mode": prediction_mode})
        return new

    # -- properties ------------------------------------------------------------
    @property
    def n_paths(self) -> int:
        return self.index.n_paths

    @property
    def n_features(self) -> int:
        return len(self.vectorizer.vocabulary_) if self.vectorizer is not None else 0

    @property
    def classes_per_level(self) -> Dict[str, int]:
        return self.index.classes_per_level

    def valid_paths(self) -> pd.DataFrame:
        return self.index.valid_paths()

    # -- inference ------------------------------------------------------------
    def transform(self, texts):
        return self.vectorizer.transform(pd.Series(texts).fillna("").astype(str)).tocsr()

    def logits(self, X, batch_size: int = 4096) -> List[np.ndarray]:
        return predict_logits(self.network, X, self.device, batch_size=batch_size)

    def frame_from_logits(self, level_logits: List[np.ndarray], mode: Optional[str] = None,
                          batch_size: int = DEFAULT_BATCH_SIZE) -> pd.DataFrame:
        """Prediction columns from precomputed logits (lets the grid search score
        every prediction_mode from one forward pass)."""
        mode = mode or self.hp.prediction_mode
        n = level_logits[0].shape[0]
        L = len(level_logits)
        best = np.empty(n, dtype=np.int64)
        conf = np.empty((n, L))
        margin = np.empty((n, L))
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            b, c, m = self.index.score([lg[s:e] for lg in level_logits], mode)
            best[s:e], conf[s:e], margin[s:e] = b, c, m
        return self.index.frame(best, conf, margin)

    def predict_frame(self, texts=None, X=None, batch_size: int = DEFAULT_BATCH_SIZE) -> pd.DataFrame:
        """Predicted label per level plus L{d} Confidence and L{d} Margin."""
        if X is None:
            X = self.transform(texts)
        return self.frame_from_logits(self.logits(X), batch_size=batch_size)

    def input_quality(self, texts) -> pd.DataFrame:
        """n_tokens, n_known and oov_rate against the vocabulary (as in the NB repo)."""
        vec = self.vectorizer
        pre, tok = vec.build_preprocessor(), vec.build_tokenizer()
        stop = vec.get_stop_words() or frozenset()
        vocab = vec.vocabulary_
        n_tok, n_known = [], []
        for doc in pd.Series(texts).fillna("").astype(str):
            toks = [t for t in tok(pre(doc)) if t not in stop]
            n_tok.append(len(toks))
            n_known.append(sum(1 for t in toks if t in vocab))
        n_tok, n_known = np.asarray(n_tok), np.asarray(n_known)
        oov = np.where(n_tok > 0, 1.0 - n_known / np.maximum(n_tok, 1), 1.0)
        return pd.DataFrame({"n_tokens": n_tok, "n_known": n_known, "oov_rate": oov})
