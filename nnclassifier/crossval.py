"""Cross-validation and grid search with on-disk checkpoints.

An evaluation lives in outputs/evaluation_<ts>/:

    evaluation_config.json         CV settings, columns, candidate list
    dataset/data.parquet           the exact cleaned rows evaluated (so a resume
                                   never depends on re-pulling SQL)
    dataset/cleaner.pkl, metadata.json
    predictions/candidate_<k>/split_<s>.parquet
                                   out-of-sample predictions for one candidate
                                   on one fold/repeat, written as soon as done
    results.csv, split_metrics.csv summary tables (rebuilt from the parquet files)
    best/                          exported predictions, bucket tables and plots
                                   for the best candidate

    checkpoints/group_<g>/split_<s>/
                                   per-epoch training state of the fold in progress
                                   (deleted once that fold's predictions are written)

Memory: only one network is alive at a time, and per row only the predicted
path, per-level confidence/margin and input-quality columns are kept. Grid
candidates that differ only in prediction_mode share one trained network per
fold: it is trained once and its logits are scored in every mode.

Splits are made once on the full dataset. The rare-path threshold is applied
to each split's training rows only; every held-out row is predicted.

Inside each split's training rows, `validation_size` of them (chosen by a hash
of FOLD_KEY_COL, so the choice survives a restart) are held out for early
stopping.

Note: a candidate added later that differs from an existing group only in
prediction_mode joins that group, and the group's finished splits are then
retrained for it (trained networks are not kept, to save disk). Include every
prediction_mode wanted from the start.

Resume: point RESUME_FROM at the folder. Finished (candidate, split) files are
skipped, and a fold interrupted mid-training resumes from its last saved
epoch. TIME_BUDGET_HOURS stops the run by itself after the epoch in progress.
New candidates in the notebook's grid are appended; CV settings must match the
original run.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import paths
from .config import CVSettings, HyperParams
from .data import PreparedData, filter_rare_paths, write_json
from .evaluation import headline
from .folds import holdout_splits, id_hash_folds, id_hash_sample, stratified_folds
from .predict import accuracy_by_level, attach_names

ROW_COL = "_row"


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


@dataclass
class Columns:
    text_col: str
    cleaned_col: str
    level_columns: List[str]
    name_columns: List[str]
    id_cols: List[str]

    def to_dict(self):
        return dict(self.__dict__)


class Evaluation:
    """One evaluation folder. Create with Evaluation.create(...) or Evaluation.open(...)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        cfg = json.loads((self.folder / "evaluation_config.json").read_text())
        self.config = cfg
        self.cv = CVSettings(**cfg["cv"])
        self.cols = Columns(**cfg["columns"])
        self.candidates = [HyperParams.from_dict(c) for c in cfg["candidates"]]
        self.grid_search = cfg["grid_search"]
        self._data: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    @property
    def split_col(self) -> str:
        return "fold" if self.cv.cv_type == "oof" else "repeat"

    @property
    def n_splits(self) -> int:
        return self.cv.n_folds if self.cv.cv_type == "oof" else self.cv.n_repeats

    @property
    def data(self) -> pd.DataFrame:
        if self._data is None:
            self._data = pd.read_parquet(self.folder / "dataset" / "data.parquet")
        return self._data

    def _pred_path(self, cand: int, split: int) -> Path:
        return self.folder / "predictions" / f"candidate_{cand:03d}" / f"split_{split}.parquet"

    def is_done(self, cand: int, split: int) -> bool:
        return self._pred_path(cand, split).is_file()

    # ------------------------------------------------------------------
    @classmethod
    def create(cls, prepared: PreparedData, candidates: Sequence[HyperParams], cv: CVSettings,
               columns: Columns, grid_search: bool, folder: Optional[Path] = None,
               sample_frac: Optional[float] = None, sample_seed: int = 0) -> "Evaluation":
        """sample_frac: evaluate on about this share of rows only (for exploring a grid
        quickly). Rows are chosen by a hash of FOLD_KEY_COL, so the NB and NN repos
        sample the same items for the same SAMPLE_FRAC / SAMPLE_SEED."""
        import joblib

        folder = folder or paths.new_folder(paths.OUTPUTS_DIR, "evaluation_")
        (folder / "dataset").mkdir(parents=True, exist_ok=True)
        df = prepared.df
        keep = list(OrderedDict.fromkeys(
            [c for c in columns.id_cols if c in df.columns]
            + ([cv.fold_key_col] if cv.fold_key_col in df.columns else [])
            + columns.level_columns
            + [c for c in columns.name_columns if c in df.columns]
            + [columns.text_col, columns.cleaned_col]
        ))
        if cv.cv_type == "oof" and cv.fold_method == "id_hash" and cv.fold_key_col not in df.columns:
            raise KeyError(f"FOLD_KEY_COL {cv.fold_key_col!r} not in data columns {list(df.columns)}")
        data = df[keep].copy()
        n_before = len(data)
        if sample_frac is not None and sample_frac < 1:
            key = cv.fold_key_col if cv.fold_key_col in data.columns else columns.id_cols[0]
            data = data.loc[id_hash_sample(data[key], sample_frac, sample_seed)].reset_index(drop=True)
            print(f"[evaluation] SAMPLE_FRAC={sample_frac}: {len(data):,} of {n_before:,} rows kept")
        data[ROW_COL] = np.arange(len(data))
        _atomic_parquet(data, folder / "dataset" / "data.parquet")
        joblib.dump(prepared.cleaner, folder / "dataset" / "cleaner.pkl", compress=3)
        write_json(folder / "dataset" / "metadata.json", prepared.metadata)
        cfg = {
            "created": folder.name.replace("evaluation_", ""),
            "grid_search": bool(grid_search),
            "cv": cv.to_dict(),
            "columns": columns.to_dict(),
            "candidates": [c.to_dict() for c in candidates],
            "n_rows": int(len(data)),
            "sample_frac": sample_frac,
            "sample_seed": sample_seed if sample_frac is not None else None,
            "data_source": prepared.metadata.get("source"),
            "cleaning": prepared.metadata.get("cleaning"),
        }
        write_json(folder / "evaluation_config.json", cfg)
        print(f"[evaluation] created {folder}")
        return cls(folder)

    @classmethod
    def open(cls, name: str, candidates: Optional[Sequence[HyperParams]] = None,
             cv: Optional[CVSettings] = None) -> "Evaluation":
        folder = paths.find_folder(name, paths.OUTPUTS_DIR, prefix="evaluation_")
        ev = cls(folder)
        if cv is not None and cv.relevant() != ev.cv.relevant():
            raise ValueError(
                "CV settings differ from the run being resumed.\n"
                f"  saved   : {ev.cv.relevant()}\n  notebook: {cv.relevant()}"
            )
        if candidates:
            have = {json.dumps(c.effective(), sort_keys=True) for c in ev.candidates}
            new = [c for c in candidates if json.dumps(c.effective(), sort_keys=True) not in have]
            if new:
                ev.config["candidates"] += [c.to_dict() for c in new]
                ev.candidates += list(new)
                write_json(folder / "evaluation_config.json", ev.config)
                print(f"[evaluation] appended {len(new)} new candidate(s) from the notebook grid")
        done = sum(ev.is_done(c, s) for c in range(len(ev.candidates)) for s in range(ev.n_splits))
        total = len(ev.candidates) * ev.n_splits
        print(f"[evaluation] resuming {folder.name}: {done}/{total} (candidate, split) fits done")
        return ev

    # ------------------------------------------------------------------
    def _splits(self, df: pd.DataFrame) -> List[Tuple[int, np.ndarray]]:
        cv = self.cv
        if cv.cv_type == "oof":
            if cv.fold_method == "id_hash":
                folds = id_hash_folds(df[cv.fold_key_col], cv.n_folds, cv.fold_seed)
            else:
                folds = stratified_folds(df[self.cols.level_columns[-1]], cv.n_folds, cv.fold_seed)
            return [(f, folds == f) for f in range(cv.n_folds)]
        return list(holdout_splits(len(df), cv.n_repeats, cv.test_size, cv.holdout_seed))

    def _info_path(self, cand: int, split: int) -> Path:
        return self._pred_path(cand, split).with_suffix(".json")

    def _groups(self) -> "OrderedDict[str, List[int]]":
        groups: "OrderedDict[str, List[int]]" = OrderedDict()
        for i, hp in enumerate(self.candidates):
            groups.setdefault(hp.training_key(), []).append(i)
        return groups

    def _ckpt_dir(self, group: int, split: int) -> Path:
        return self.folder / "checkpoints" / f"group_{group:03d}" / f"split_{split}"

    def _key_col(self) -> str:
        return self.cv.fold_key_col if self.cv.fold_key_col in self.data.columns else self.cols.id_cols[0]

    def run(self, tracker=None, batch_size: int = 2000, time_budget_hours: Optional[float] = None,
            checkpoint_every_minutes: float = 0.0, device: Optional[str] = "auto",
            verbose: bool = True) -> pd.DataFrame:
        """Train/predict every outstanding (candidate, split); returns results().

        Safe to interrupt and to run again: it continues where it stopped.
        """
        from .model import NNClassifier

        cols, levels = self.cols, self.cols.level_columns
        deadline = time.time() + time_budget_hours * 3600 if time_budget_hours else None
        total = len(self.candidates) * self.n_splits
        done = sum(self.is_done(c, s) for c in range(len(self.candidates)) for s in range(self.n_splits))
        # Splits are made on the full dataset, identical for every candidate. The rare-path
        # threshold is applied to the TRAINING part only (as in deployment); every held-out
        # row is predicted, so the OOF file covers all rows and candidates stay comparable.
        splits = self._splits(self.data)
        key_col = self._key_col()
        paused = False
        for g, (key, cids) in enumerate(self._groups().items()):
            if paused:
                break
            if all(self.is_done(c, s) for c in cids for s in range(self.n_splits)):
                continue
            base = self.candidates[cids[0]]
            modes = sorted({self.candidates[c].prediction_mode for c in cids})
            print(f"\n[group {g}] candidates {cids} (prediction modes {modes}) share one network per "
                  f"{self.split_col}")
            for split, test in splits:
                pending = [c for c in cids if not self.is_done(c, split)]
                if not pending:
                    continue
                if deadline is not None and time.time() >= deadline:
                    print(f"[evaluation] time budget used up before group {g} {self.split_col} {split}; "
                          "run again to continue")
                    paused = True
                    break
                t0 = time.time()
                held = self.data.loc[test].reset_index(drop=True)
                train_part, info = filter_rare_paths(self.data.loc[~test], levels, base.rare_path_threshold)
                if info["rows_after"] == 0:
                    raise ValueError(f"rare_path_threshold={base.rare_path_threshold} leaves no training rows")
                is_val = validation_mask(train_part[key_col], base.validation_size, base.seed)
                fit_df, val_df = train_part.loc[~is_val], train_part.loc[is_val]
                print(f"  {self.split_col} {split}: {len(fit_df):,} training + {len(val_df):,} validation rows "
                      f"({info['rows_dropped']:,} rare-path rows dropped); predicting {len(held):,} held-out rows")
                clf = NNClassifier(levels, base, device=device)
                ckpt = self._ckpt_dir(g, split)
                hist = clf.fit(fit_df[cols.cleaned_col], fit_df[levels], val_df[cols.cleaned_col], val_df[levels],
                               checkpoint_dir=ckpt, deadline=deadline,
                               checkpoint_every_seconds=checkpoint_every_minutes * 60, verbose=verbose)
                if not hist.completed:
                    print(f"[evaluation] paused during group {g} {self.split_col} {split} after epoch "
                          f"{hist.epochs_run}; run again to resume from there")
                    paused = True
                    break
                X = clf.transform(held[cols.cleaned_col])
                logits = clf.logits(X)
                quality = clf.input_quality(held[cols.cleaned_col])
                ident = held[[c for c in cols.id_cols if c in held.columns] + [ROW_COL]]
                actual = held[levels].rename(columns={c: f"Actual {c}" for c in levels})
                train_info = {**hist.summary(), "n_fit_rows": int(len(fit_df)), "n_val_rows": int(len(val_df)),
                              "rare_path_rows_dropped": info["rows_dropped"], "n_features": clf.n_features,
                              "n_paths": clf.n_paths}
                hist_df = hist.to_frame(levels)
                for c in pending:
                    hp = self.candidates[c]
                    pred = clf.frame_from_logits(logits, mode=hp.prediction_mode, batch_size=batch_size)
                    table = pd.concat([ident, pd.DataFrame({self.split_col: np.full(len(held), split)}),
                                       actual, pred, quality], axis=1)
                    path = self._pred_path(c, split)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    hist_df.to_csv(path.with_name(f"split_{split}_history.csv"), index=False)
                    write_json(self._info_path(c, split), train_info)
                    _atomic_parquet(table, path)          # written last: marks the (candidate, split) done
                    acc = accuracy_by_level(table, levels)
                    done += 1
                    print(f"  [{done}/{total}] candidate {c} ({hp.prediction_mode}) {self.split_col} {split}: "
                          + " ".join(f"{k.split()[0]}={v:.4f}" for k, v in acc.items())
                          + f"  (best epoch {hist.best_epoch} of {hist.epochs_run}, "
                            f"{(time.time() - t0) / 60:.1f} min this session)")
                    del pred, table
                shutil.rmtree(ckpt, ignore_errors=True)
                del clf, X, logits, quality, held, train_part, fit_df, val_df
                gc.collect()

        results = self.results(refresh=True)
        if tracker is not None and not paused:
            self._log(tracker, results)
        return results

    def status(self) -> pd.DataFrame:
        """One row per (candidate, split): done, training in progress (epoch saved), or not started."""
        groups = self._groups()
        group_of = {c: g for g, cids in enumerate(groups.values()) for c in cids}
        rows = []
        for c in range(len(self.candidates)):
            for s in range(self.n_splits):
                r = {"candidate": c, self.split_col: s, "group": group_of[c]}
                if self.is_done(c, s):
                    info = json.loads(self._info_path(c, s).read_text()) if self._info_path(c, s).is_file() else {}
                    r.update(status="done", best_epoch=info.get("best_epoch"), epochs=info.get("epochs_run"),
                             train_minutes=round(info.get("train_seconds", float("nan")) / 60, 1))
                else:
                    st = self._ckpt_dir(group_of[c], s) / "state.json"
                    if st.is_file():
                        state = json.loads(st.read_text())
                        e = state.get("epoch")
                        r.update(status="trained, predictions not yet written" if state.get("finished")
                                 else f"in progress (epoch {e} saved)", epochs=e)
                    else:
                        r.update(status="not started")
                rows.append(r)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def split_metrics(self) -> pd.DataFrame:
        levels = self.cols.level_columns
        need = [f"Predicted {c}" for c in levels] + [f"Actual {c}" for c in levels]
        rows = []
        for c in range(len(self.candidates)):
            for s in range(self.n_splits):
                p = self._pred_path(c, s)
                if p.is_file():
                    t = pd.read_parquet(p, columns=need)
                    info_p = self._info_path(c, s)
                    info = json.loads(info_p.read_text()) if info_p.is_file() else {}
                    rows.append({"candidate": c, self.split_col: s, "n_rows": len(t),
                                 **accuracy_by_level(t, levels),
                                 "best_epoch": info.get("best_epoch"), "epochs_run": info.get("epochs_run"),
                                 "train_minutes": info.get("train_seconds", float("nan")) / 60})
        return pd.DataFrame(rows)

    def results(self, refresh: bool = False) -> pd.DataFrame:
        path = self.folder / "results.csv"
        if path.is_file() and not refresh:
            return pd.read_csv(path).set_index("candidate")
        sm = self.split_metrics()
        sm.to_csv(self.folder / "split_metrics.csv", index=False)
        params = pd.DataFrame([{**hp.to_dict(), "ngram_range": str(tuple(hp.ngram_range)),
                                "hidden_dims": str(tuple(hp.hidden_dims)),
                                "level_loss_weights": None if hp.level_loss_weights is None
                                else str(tuple(hp.level_loss_weights))}
                               for hp in self.candidates])
        params.index.name = "candidate"
        if sm.empty:
            return params
        acc_cols = [c for c in sm.columns if c.endswith("Accuracy")]
        agg = sm.groupby("candidate").agg(
            splits_done=(self.split_col, "nunique"), n_rows=("n_rows", "sum"),
            **{f"{c}": (c, "mean") for c in acc_cols},
            **{f"{c} std": (c, "std") for c in acc_cols},
            best_epoch_median=("best_epoch", "median"), epochs_run_max=("epochs_run", "max"),
            train_minutes_total=("train_minutes", "sum"),
        )
        out = params.join(agg, how="left")
        out["complete"] = out["splits_done"].fillna(0).astype(int) == self.n_splits
        out.to_csv(path)
        return out

    def best(self, metric: str = "L4 Accuracy") -> Tuple[int, HyperParams, pd.Series]:
        res = self.results(refresh=True)
        if "complete" not in res.columns or not res["complete"].fillna(False).astype(bool).any():
            raise RuntimeError("No candidate has finished every split yet")
        res = res[res["complete"].fillna(False).astype(bool)]
        if res.empty:
            raise RuntimeError("No candidate has finished every split yet")
        if metric not in res.columns:
            raise KeyError(f"SELECTION_METRIC {metric!r} not in {list(res.columns)}")
        cid = int(res[metric].idxmax())
        return cid, self.candidates[cid], res.loc[cid]

    def predictions(self, cand: int, with_text: bool = True) -> pd.DataFrame:
        parts = [pd.read_parquet(self._pred_path(cand, s))
                 for s in range(self.n_splits) if self.is_done(cand, s)]
        pred = pd.concat(parts, ignore_index=True)
        if with_text:
            text = self.data[[ROW_COL, self.cols.text_col, self.cols.cleaned_col]]
            pred = pred.merge(text, on=ROW_COL, how="left")
        return pred.sort_values([self.split_col, ROW_COL]).reset_index(drop=True)

    def headline(self, cand: int) -> pd.DataFrame:
        pred = self.predictions(cand, with_text=False)
        return headline(pred, self.cols.level_columns, split_col=self.split_col)

    def export(self, cand: int, folder: Optional[Path] = None) -> Path:
        """Write the candidate's predictions (ensemble format) plus a JSON sidecar."""
        folder = Path(folder or self.folder / "best")
        folder.mkdir(parents=True, exist_ok=True)
        pred = self.predictions(cand).drop(columns=[ROW_COL])
        # names, as in batch predictions (lookup built from the evaluated rows)
        lvl, names = self.cols.level_columns, [c for c in self.cols.name_columns if c in self.data.columns]
        if names:
            lookup = self.data[lvl + names].drop_duplicates()
            pred = attach_names(pred, lookup, lvl, names)
        out = folder / ("oof_predictions.csv" if self.cv.cv_type == "oof" else "holdout_predictions.csv")
        pred.to_csv(out, index=False)
        hp = self.candidates[cand]
        sidecar = {
            "model": "neural_network",
            "evaluation": self.folder.name,
            "candidate": cand,
            "n_rows": int(len(pred)),
            "cv_type": self.cv.cv_type,
            "sample_frac": self.config.get("sample_frac"),
            "sample_seed": self.config.get("sample_seed"),
            "n_folds": self.cv.n_folds if self.cv.cv_type == "oof" else None,
            "fold_seed": self.cv.fold_seed,
            "fold_key_col": self.cv.fold_key_col,
            "fold_method": self.cv.fold_method,
            "level_columns": self.cols.level_columns,
            "prediction_mode": hp.prediction_mode,
            "hyperparameters": hp.to_dict(),
            "cleaning": self.config.get("cleaning"),
            "data_source": self.config.get("data_source"),
        }
        write_json(out.with_suffix(".json"), sidecar)
        print(f"[export] {len(pred):,} rows -> {out}")
        return out

    # ------------------------------------------------------------------
    def _log(self, tracker, results: pd.DataFrame) -> None:
        tracker.log_params({"cv": self.cv.to_dict(), "grid_search": self.grid_search,
                            "n_candidates": len(self.candidates), "evaluation_folder": self.folder.name})
        tracker.log_table(results.reset_index(), "results.csv")
        sm = self.split_metrics()
        for c, hp in enumerate(self.candidates):
            row = results.loc[c] if c in results.index else None
            with tracker.child(f"candidate_{c:03d}"):
                tracker.log_params(hp.to_dict())
                if row is not None:
                    tracker.log_metrics({k: row[k] for k in results.columns if "Accuracy" in k})
                for _, r in sm[sm["candidate"] == c].iterrows():
                    tracker.log_metrics({k: r[k] for k in sm.columns if k.endswith("Accuracy")},
                                        step=int(r[self.split_col]), prefix="split ")


def validation_mask(keys, size: float, seed: int) -> np.ndarray:
    """True for the ~`size` share of training rows held out for early stopping.

    Decided by a hash of the key (sha1 of "validation|seed|key"), so it depends
    only on the item, never on row order, and is the same after a restart.
    Duplicate keys land on the same side.
    """
    k = pd.Series(keys, dtype=object).astype(str).str.strip()
    out = np.empty(len(k), dtype=bool)
    for i, key in enumerate(k):
        digest = hashlib.sha1(f"validation|{seed}|{key}".encode("utf-8")).digest()
        out[i] = int.from_bytes(digest[:8], "big") / 2.0 ** 64 < size
    return out
