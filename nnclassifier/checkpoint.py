"""Resumable, crash-safe storage for training state and network weights.

Objects are serialised with torch.save into memory and written as shards of
at most `max_file_mb` MB (the Databricks workspace mount rejects large single
files with 'File too large'). A checkpoint is a directory:

    state.json                     committed last, by atomic rename: the commit point
    <part>.g<generation>.part<k>   shards of each saved object

A save writes a new generation next to the old one, then replaces state.json,
then deletes shards the new state.json does not reference. An interruption at
any moment leaves either the previous or the new checkpoint intact.

write_object / read_object use the same sharding for single files such as a
saved model's network weights.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_MAX_FILE_MB = 400


def _torch():
    from .bootstrap import ensure_torch

    return ensure_torch(verbose=False)


def _fsync(path: Path) -> None:
    try:
        with open(path, "rb+") as fh:
            os.fsync(fh.fileno())
    except OSError:  # some FUSE mounts do not support fsync
        pass


def _write_shards(blob, folder: Path, stem: str, max_file_mb: int) -> List[str]:
    size = max(1, int(max_file_mb)) * 1024 * 1024
    blob = memoryview(blob)                      # slicing a memoryview does not copy
    names = []
    for k, start in enumerate(range(0, max(len(blob), 1), size)):
        name = f"{stem}.part{k:03d}"
        tmp = folder / (name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(blob[start:start + size])
        _fsync(tmp)
        os.replace(tmp, folder / name)
        names.append(name)
    return names


def _read_shards(folder: Path, names: List[str], n_bytes: int) -> bytes:
    blob = b"".join((folder / n).read_bytes() for n in names)
    if len(blob) != n_bytes:
        raise IOError(f"{folder}: expected {n_bytes} bytes, read {len(blob)} (incomplete shards)")
    return blob


def _dumps(obj: Any) -> memoryview:
    buf = io.BytesIO()
    _torch().save(obj, buf)
    return buf.getbuffer()                       # a view, not a copy of the serialised bytes


def _loads(blob: bytes, map_location="cpu") -> Any:
    return _torch().load(io.BytesIO(blob), map_location=map_location, weights_only=False)


# ---------------------------------------------------------------------------
# Single objects (e.g. models/model_<ts>/network.*)
# ---------------------------------------------------------------------------

def write_object(obj: Any, folder: Path, stem: str, max_file_mb: int = DEFAULT_MAX_FILE_MB) -> Dict[str, Any]:
    """Save obj as <stem>.partNNN shards plus <stem>.json describing them."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    blob = _dumps(obj)
    names = _write_shards(blob, folder, stem, max_file_mb)
    meta = {"files": names, "bytes": len(blob)}
    (folder / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def read_object(folder: Path, stem: str, map_location="cpu") -> Any:
    folder = Path(folder)
    meta = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
    return _loads(_read_shards(folder, meta["files"], meta["bytes"]), map_location)


# ---------------------------------------------------------------------------
# Training checkpoints
# ---------------------------------------------------------------------------

class TrainingCheckpoint:
    """One resumable training state per directory."""

    STATE = "state.json"

    def __init__(self, directory, max_file_mb: int = DEFAULT_MAX_FILE_MB):
        self.dir = Path(directory)
        self.max_file_mb = int(max_file_mb)

    def exists(self) -> bool:
        return (self.dir / self.STATE).is_file()

    def state(self) -> Optional[Dict[str, Any]]:
        p = self.dir / self.STATE
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def save(self, parts: Dict[str, Any], state: Dict[str, Any], keep: Optional[Dict[str, str]] = None,
             alias: Optional[Dict[str, str]] = None) -> None:
        """Write `parts` ({name: object}) and commit `state`.

        keep:  names of parts from the previous generation to carry forward
               unchanged (e.g. 'best' weights when they have not improved).
        alias: {name: other} records part `name` as the same files as part
               `other` of this save (e.g. 'best' = 'model' in an improving epoch),
               so identical weights are not written twice.
        """
        self.dir.mkdir(parents=True, exist_ok=True)
        old = self.state() or {}
        gen = int(old.get("generation", 0)) + 1
        index: Dict[str, Any] = {}
        for name in keep or {}:
            if name in old.get("parts", {}):
                index[name] = old["parts"][name]
        for name, obj in parts.items():
            blob = _dumps(obj)
            files = _write_shards(blob, self.dir, f"{name}.g{gen:05d}", self.max_file_mb)
            index[name] = {"files": files, "bytes": len(blob)}
            del blob
        for name, other in (alias or {}).items():
            index[name] = dict(index[other])
        record = {**state, "generation": gen, "parts": index,
                  "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = self.dir / (self.STATE + ".tmp")
        tmp.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        _fsync(tmp)
        os.replace(tmp, self.dir / self.STATE)       # commit
        referenced = {f for p in index.values() for f in p["files"]} | {self.STATE}
        for f in self.dir.iterdir():
            if f.name not in referenced:
                try:
                    f.unlink()
                except OSError:
                    pass

    def load_part(self, name: str, map_location="cpu") -> Any:
        st = self.state()
        if st is None or name not in st.get("parts", {}):
            raise KeyError(f"No part {name!r} in checkpoint {self.dir}")
        p = st["parts"][name]
        return _loads(_read_shards(self.dir, p["files"], p["bytes"]), map_location)

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)
