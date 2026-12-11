"""Saving and loading trained models (models/model_<ts>/).

Folder contents (same layout as the NB repo; the per-level NB models are
replaced by the network):

    vectorizer.pkl             fitted vectorizer (vocabulary, idf)
    network.json, network.partNNN
                               network weights + constructor arguments, split
                               into files under 400 MB (Databricks mount limit)
    path_index.pkl             level columns, class tables, valid-path index
    cleaner.pkl                the exact cleaning method (frozen code, term lists,
                               settings, English word list, learned vocabulary,
                               append fields)
    <cleaning method>/         readable copy of the cleaning-method folder
    vocabulary.txt             the step-11 vocabulary learned from the training data
    hierarchy_lookup.csv       level IDs -> names, from the training rows
    hyperparameters.json       every hyperparameter
    cleaning.json              readable summary of cleaner.pkl
    training_data.json         where the training data came from, row counts
    history.csv                loss / validation accuracy per epoch
    manifest.json              fingerprint, sizes, versions, file list
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from . import __version__, paths
from .checkpoint import read_object, write_object
from .cleaning import Cleaner
from .config import HyperParams
from .data import write_json
from .hierarchy import PathIndex


def _fingerprint(clf) -> str:
    payload = json.dumps({
        "n_features": clf.n_features,
        "levels": clf.level_columns,
        "n_paths": clf.n_paths,
        "classes": clf.index.n_classes(),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _versions() -> Dict[str, str]:
    import numpy, scipy, sklearn, torch

    return {"nnclassifier": __version__, "torch": torch.__version__, "scikit-learn": sklearn.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}


def save_model(folder: Path, clf, cleaner: Cleaner, lookup: Optional[pd.DataFrame],
               training_metadata: Dict[str, Any], notes: str = "") -> Dict[str, Path]:
    import joblib

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Path] = {}

    files["vectorizer"] = folder / "vectorizer.pkl"
    joblib.dump(clf.vectorizer, files["vectorizer"], compress=3)
    net = clf.network
    state = {k: v.detach().to("cpu") for k, v in net.state_dict().items()}
    meta = write_object({"state_dict": state, "init_kwargs": net.init_kwargs(),
                         "class_name": type(net).__name__}, folder, "network")
    files["network"] = folder / "network.json"
    files["path_index"] = folder / "path_index.pkl"
    joblib.dump(clf.index, files["path_index"], compress=3)
    files["cleaner"] = folder / "cleaner.pkl"
    joblib.dump(cleaner, files["cleaner"], compress=3)
    files.update(cleaner.export(folder))
    if lookup is not None:
        files["hierarchy_lookup"] = folder / "hierarchy_lookup.csv"
        lookup.drop_duplicates().to_csv(files["hierarchy_lookup"], index=False)
    files["hyperparameters"] = folder / "hyperparameters.json"
    write_json(files["hyperparameters"], clf.hp.to_dict())
    files["cleaning"] = folder / "cleaning.json"
    write_json(files["cleaning"], cleaner.describe())
    files["training_data"] = folder / "training_data.json"
    write_json(files["training_data"], training_metadata)
    if clf.history is not None:
        files["history"] = folder / "history.csv"
        clf.history.to_frame(clf.level_columns).to_csv(files["history"], index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "folder": folder.name,
        "model": "neural_network",
        "fingerprint": _fingerprint(clf),
        "level_columns": clf.level_columns,
        "n_features": clf.n_features,
        "n_paths": clf.n_paths,
        "classes_per_level": clf.classes_per_level,
        "n_training_rows": training_metadata.get("n_training_rows"),
        "prediction_mode": clf.hp.prediction_mode,
        "hyperparameters": clf.hp.to_dict(),
        "history": clf.history.summary() if clf.history is not None else None,
        "cleaning_method": cleaner.method_name,
        "network_files": meta["files"],
        "versions": _versions(),
        "notes": notes,
    }
    files["manifest"] = folder / "manifest.json"
    manifest["files"] = {k: v.name for k, v in files.items()}
    write_json(files["manifest"], manifest)
    return files


@dataclass
class LoadedModel:
    folder: Path
    clf: Any
    cleaner: Cleaner
    lookup: Optional[pd.DataFrame]
    manifest: Dict[str, Any]
    training_metadata: Dict[str, Any]


def latest_model_dir() -> Path:
    return paths.find_folder("latest", paths.MODELS_DIR, prefix="model_")


def load_model(name: Optional[str] = None, verify: bool = True, device: Optional[str] = "auto") -> LoadedModel:
    """Load models/model_<ts>/ (None or 'latest' = most recent)."""
    import joblib

    from .model import NNClassifier
    from .network import SparseInputMLP

    folder = paths.find_folder(name, paths.MODELS_DIR, prefix="model_")
    manifest = json.loads((folder / "manifest.json").read_text())
    hp = HyperParams.from_dict(json.loads((folder / "hyperparameters.json").read_text()))
    index: PathIndex = joblib.load(folder / "path_index.pkl")
    clf = NNClassifier(index.level_columns, hp, device=device)
    clf.index = index
    clf.vectorizer = joblib.load(folder / "vectorizer.pkl")
    obj = read_object(folder, "network")
    net = SparseInputMLP(**obj["init_kwargs"])
    net.load_state_dict(obj["state_dict"])
    net.eval()
    clf.network = net.to(clf.device)
    clf.fitted_ = True
    if verify and _fingerprint(clf) != manifest["fingerprint"]:
        raise ValueError(f"Model in {folder} does not match its manifest fingerprint")
    cleaner = joblib.load(folder / "cleaner.pkl")
    lookup_path = folder / "hierarchy_lookup.csv"
    lookup = pd.read_csv(lookup_path, dtype=str) if lookup_path.is_file() else None
    tmeta_path = folder / "training_data.json"
    tmeta = json.loads(tmeta_path.read_text()) if tmeta_path.is_file() else {}
    return LoadedModel(folder, clf, cleaner, lookup, manifest, tmeta)
