"""Hyperparameters and evaluation settings.

There is deliberately no hidden default here that the notebooks rely on:
every notebook spells out every hyperparameter. The defaults below exist only
so the classes can be constructed in tests.

CVSettings, expand_grid and params_table are the same as in the NB repo.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

PREDICTION_MODES = ("independent", "conditional", "flattened")
VECTORIZER_KINDS = ("tfidf", "count")
EARLY_STOPPING_METRICS = ("accuracy", "val_loss")

# How the vectorizer splits cleaned text into tokens.
#   whitespace: every space-separated word is a token, exactly as the cleaning method
#               defines words - keeps <SIZE>IN, <COLOR> and single characters intact
#   sklearn:    sklearn's default, runs of 2+ word characters (<SIZE>IN -> 'size', 'in')
TOKEN_PATTERNS = {"whitespace": r"(?u)\S+", "sklearn": r"(?u)\b\w\w+\b"}

# Parameters that only matter for one vectorizer kind. Used to de-duplicate
# grid candidates that would otherwise be identical models.
TFIDF_ONLY = ("sublinear_tf", "norm", "use_idf")

# Fields stored as tuples (JSON gives lists back)
_TUPLE_FIELDS = ("ngram_range", "hidden_dims", "level_loss_weights")


@dataclass
class HyperParams:
    """Every tunable setting of the model, flat, with notebook-friendly names."""

    # --- vectorizer (same fields as the NB repo) ---------------------------
    vectorizer_kind: str = "count"          # 'tfidf' or 'count'
    max_features: Optional[int] = None      # None = keep the whole vocabulary
    ngram_range: Tuple[int, int] = (1, 2)
    min_df: Any = 3                         # int = documents, float = proportion
    max_df: Any = 0.95
    stop_words: Optional[str] = None
    sublinear_tf: bool = True               # tfidf only
    binary: bool = True
    norm: Optional[str] = "l2"              # tfidf only: 'l1', 'l2' or None
    use_idf: bool = True                    # tfidf only
    ordered_bigrams: bool = False           # False: 'A B' and 'B A' are the same bigram
    token_pattern: str = "whitespace"       # 'whitespace' | 'sklearn' | a regex
    # --- network -----------------------------------------------------------
    hidden_dims: Tuple[int, ...] = (512, 256)   # first entry = EmbeddingBag width
    dropout: float = 0.2
    feature_dropout: float = 0.0            # drops input features (the EmbeddingBag has no weight decay)
    # --- training ----------------------------------------------------------
    batch_size: int = 512
    max_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5              # AdamW, dense layers only
    label_smoothing: float = 0.05
    patience: int = 6                       # early stopping: epochs without improvement
    scheduler_patience: int = 3             # ReduceLROnPlateau on validation loss
    scheduler_factor: float = 0.5
    early_stopping_metric: str = "accuracy" # 'accuracy' (deepest level) | 'val_loss'
    level_loss_weights: Optional[Tuple[float, ...]] = None   # None = equal weights
    sparse_grad: bool = True                # SparseAdam on the EmbeddingBag
    validation_size: float = 0.1            # share of training rows held out for early stopping
    seed: int = 42
    # --- hierarchy / data --------------------------------------------------
    prediction_mode: str = "independent"    # 'independent' | 'conditional' | 'flattened'
    rare_path_threshold: int = 5            # drop training rows whose path occurs fewer times than this

    def __post_init__(self):
        for f in _TUPLE_FIELDS:
            v = getattr(self, f)
            if isinstance(v, list):
                setattr(self, f, tuple(v))
        self.validate()

    # ------------------------------------------------------------------
    def validate(self) -> None:
        if self.vectorizer_kind not in VECTORIZER_KINDS:
            raise ValueError(f"vectorizer_kind must be one of {VECTORIZER_KINDS}")
        if self.prediction_mode not in PREDICTION_MODES:
            raise ValueError(f"prediction_mode must be one of {PREDICTION_MODES}")
        if self.early_stopping_metric not in EARLY_STOPPING_METRICS:
            raise ValueError(f"early_stopping_metric must be one of {EARLY_STOPPING_METRICS}")
        lo, hi = self.ngram_range
        if not (1 <= lo <= hi):
            raise ValueError(f"invalid ngram_range {self.ngram_range}")
        if not self.ordered_bigrams and not (lo <= 2 <= hi):
            raise ValueError("ordered_bigrams=False needs 2 inside ngram_range")
        if int(self.rare_path_threshold) < 1:
            raise ValueError("rare_path_threshold must be >= 1")
        if isinstance(self.min_df, float) and self.min_df >= 1.0:
            raise ValueError("a float min_df is a proportion and must be < 1.0")
        if isinstance(self.max_df, int) and not isinstance(self.max_df, bool) and self.max_df <= 1:
            raise ValueError("an int max_df is a document count; use a float (e.g. 1.0) for a proportion")
        if not self.hidden_dims or any(int(h) < 1 for h in self.hidden_dims):
            raise ValueError("hidden_dims needs at least one positive layer width, e.g. (512, 256)")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 <= self.feature_dropout < 1.0:
            raise ValueError("dropout and feature_dropout must be in [0, 1)")
        if not 0.0 < self.validation_size < 0.5:
            raise ValueError("validation_size must be between 0 and 0.5")
        if self.learning_rate <= 0 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("learning_rate, max_epochs and patience must be positive")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2 (BatchNorm cannot train on single rows)")

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for f in _TUPLE_FIELDS:
            if d[f] is not None:
                d[f] = list(d[f])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HyperParams":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def effective(self) -> Dict[str, Any]:
        """Settings that actually change the model (tfidf-only ones blanked for 'count')."""
        d = self.to_dict()
        if self.vectorizer_kind == "count":
            for k in TFIDF_ONLY:
                d[k] = None
        return d

    def training_key(self) -> str:
        """Everything that determines the trained network.

        prediction_mode only changes how the trained heads are combined into
        path scores, so grid candidates differing only in prediction_mode share
        one trained network per fold.
        """
        d = self.effective()
        d.pop("prediction_mode")
        return json.dumps(d, sort_keys=True)

    def label(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.to_dict().items())


# ---------------------------------------------------------------------------
# Grid handling (same as the NB repo)
# ---------------------------------------------------------------------------

def _as_list(value: Any) -> List[Any]:
    # A tuple is a single value (e.g. ngram_range=(1, 2)); only lists are grids.
    return list(value) if isinstance(value, list) else [value]


def expand_grid(spec: Dict[str, Any], grid_search: bool) -> List[HyperParams]:
    """Turn the notebook's HYPERPARAMETERS dict into candidate HyperParams.

    With grid_search=False every entry must be a scalar or a one-element list.
    Candidates that would produce identical models are de-duplicated.
    """
    known = {f.name for f in fields(HyperParams)}
    unknown = set(spec) - known
    if unknown:
        raise KeyError(f"Unknown hyperparameter(s): {sorted(unknown)}. Valid: {sorted(known)}")
    missing = known - set(spec)
    if missing:
        raise KeyError(
            f"Hyperparameter(s) not specified: {sorted(missing)}. "
            "Every hyperparameter must be set explicitly in the notebook."
        )
    for key in _TUPLE_FIELDS:
        v = spec.get(key)
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            raise ValueError(
                f"{key}={v} looks like a single value written as a list. Write it as a tuple, "
                f"e.g. {tuple(v)}, or as a list of tuples to search, e.g. [{tuple(v)}, ...]."
            )

    lists = {k: _as_list(v) for k, v in spec.items()}
    if not grid_search:
        multi = {k: v for k, v in lists.items() if len(v) != 1}
        if multi:
            raise ValueError(
                "GRID_SEARCH = False, so every hyperparameter must be a scalar or a "
                f"single-element list. These have several values: {sorted(multi)}"
            )

    keys = list(lists)
    seen, out = set(), []
    for combo in itertools.product(*(lists[k] for k in keys)):
        hp = HyperParams(**dict(zip(keys, combo)))
        sig = json.dumps(hp.effective(), sort_keys=True)
        if sig not in seen:
            seen.add(sig)
            out.append(hp)
    return out


@dataclass
class CVSettings:
    """How the evaluation splits the data."""

    cv_type: str = "oof"            # 'oof' (k-fold, out-of-fold) | 'repeated_holdout'
    n_folds: int = 5                # oof
    fold_method: str = "id_hash"    # oof: 'id_hash' (matches the NB repo) | 'stratified'
    fold_key_col: str = "ID"        # oof id_hash: column hashed to assign folds
    fold_seed: int = 0              # oof: hash seed / shuffle seed
    n_repeats: int = 5              # repeated_holdout
    test_size: float = 0.2          # repeated_holdout
    holdout_seed: int = 42          # repeated_holdout

    def __post_init__(self):
        self.cv_type = self.cv_type.lower()
        if self.cv_type not in ("oof", "repeated_holdout"):
            raise ValueError("cv_type must be 'oof' or 'repeated_holdout'")
        if self.fold_method not in ("id_hash", "stratified"):
            raise ValueError("fold_method must be 'id_hash' or 'stratified'")
        if self.cv_type == "oof" and self.n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if self.cv_type == "repeated_holdout" and not (0 < self.test_size < 1):
            raise ValueError("test_size must be between 0 and 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def relevant(self) -> Dict[str, Any]:
        """Only the settings that affect this cv_type (used to validate a resume)."""
        if self.cv_type == "oof":
            keys = ["cv_type", "n_folds", "fold_method", "fold_seed"]
            if self.fold_method == "id_hash":
                keys.append("fold_key_col")
        else:
            keys = ["cv_type", "n_repeats", "test_size", "holdout_seed"]
        return {k: getattr(self, k) for k in keys}


def params_table(candidates: Sequence[HyperParams]):
    """Candidates as a DataFrame, one row each (for display)."""
    import pandas as pd

    rows = []
    for i, hp in enumerate(candidates):
        d = hp.to_dict()
        for f in _TUPLE_FIELDS:
            if d[f] is not None:
                d[f] = tuple(d[f])
        rows.append({"candidate": i, **d})
    return pd.DataFrame(rows).set_index("candidate")
