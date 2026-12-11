"""Install-on-demand helpers (NLTK, PyTorch).

Called by the cleaning code when a cleaning method needs the English word list, so
notebooks never need a pip cell. Both functions are no-ops once the package
and corpus are present.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from typing import Set

NLTK_REQUIREMENT = "nltk>=3.8"


def ensure_nltk(verbose: bool = True):
    """Import nltk, pip-installing it first if it is missing."""
    try:
        import nltk  # noqa: F401
    except ImportError:
        if verbose:
            print(f"[bootstrap] nltk not found; installing {NLTK_REQUIREMENT} ...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", NLTK_REQUIREMENT]
        )
        importlib.invalidate_caches()
    import nltk

    return nltk


def ensure_word_corpus(verbose: bool = True) -> Set[str]:
    """The NLTK 'words' corpus as a lowercase set, downloading it if needed."""
    nltk = ensure_nltk(verbose=verbose)
    try:
        from nltk.corpus import words

        vocab = words.words()
    except LookupError:
        if verbose:
            print("[bootstrap] downloading NLTK 'words' corpus ...")
        nltk.download("words", quiet=True)
        from nltk.corpus import words

        vocab = words.words()
    return {w.lower() for w in vocab}


TORCH_REQUIREMENT = "torch>=2.0"
# Recent torch builds need typing_extensions >= 4.10 (typing_extensions.deprecated); older
# Databricks runtimes ship an earlier version, which breaks `import torch`.
TYPING_EXTENSIONS_REQUIREMENT = "typing_extensions>=4.10"
TORCH_INDEX_URL_ENV = "NNCLASSIFIER_TORCH_INDEX_URL"   # e.g. https://download.pytorch.org/whl/cpu

_RESTART_HELP = """
PyTorch is installed but cannot be imported in this Python session:
    {error}

Fix: install it at the top of the notebook and restart Python, then run all cells again:

    %pip install "torch>=2.0" "typing_extensions>=4.10"
    dbutils.library.restartPython()

(For the smaller CPU-only build use
    %pip install torch --index-url https://download.pytorch.org/whl/cpu
    %pip install "typing_extensions>=4.10"
 or use a Databricks ML runtime, which has PyTorch preinstalled.)
"""


def _purge(prefixes) -> None:
    """Forget half-imported modules so the next import starts clean."""
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            del sys.modules[name]


def _try_import_torch():
    try:
        import torch

        return torch, None
    except ImportError as exc:
        _purge(["torch"])
        return None, exc


def ensure_torch(verbose: bool = True):
    """Import torch, pip-installing it (and a recent typing_extensions) if needed.

    Databricks ML runtimes ship torch already. On a standard runtime it is
    installed on the driver; set the environment variable
    NNCLASSIFIER_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu first to
    get the (much smaller) CPU-only wheel. If torch cannot be imported even
    after installing (an older library already loaded in this session), the
    error explains the %pip + restartPython fix.
    """
    import os

    torch, exc = _try_import_torch()
    if torch is not None:
        return torch

    missing_torch = isinstance(exc, ModuleNotFoundError) and exc.name == "torch"
    if missing_torch:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", TORCH_REQUIREMENT]
        url = os.environ.get(TORCH_INDEX_URL_ENV)
        if url:
            cmd += ["--index-url", url]
        if verbose:
            print(f"[bootstrap] torch not found; installing {TORCH_REQUIREMENT} ...")
        subprocess.check_call(cmd)
    # torch is present (now or before) but may need a newer typing_extensions
    if verbose:
        print(f"[bootstrap] making sure {TYPING_EXTENSIONS_REQUIREMENT} is installed ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
                           TYPING_EXTENSIONS_REQUIREMENT])
    importlib.invalidate_caches()
    _purge(["typing_extensions"])          # drop the old, already-loaded copy

    torch, exc = _try_import_torch()
    if torch is not None:
        return torch
    raise RuntimeError(_RESTART_HELP.format(error=f"{type(exc).__name__}: {exc}")) from exc
