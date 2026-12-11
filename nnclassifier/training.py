"""Training loop: early stopping, LR schedule, epoch checkpoints, time budget.

    loss       sum over levels of CrossEntropy(label_smoothing) x level weight;
               targets of -1 (a validation row whose class training never saw)
               are ignored
    optimisers AdamW (dense layers, weight decay) + SparseAdam (EmbeddingBag
               table, when sparse_grad) - both on learning_rate
    schedule   ReduceLROnPlateau on validation loss (factor, scheduler_patience)
    stopping   early_stopping_metric 'accuracy' (deepest level, argmax of its
               head) or 'val_loss'; stops after `patience` epochs without
               improvement; the best epoch's weights are restored at the end

With a checkpoint directory, state is saved after every epoch (model,
optimisers, scheduler, best weights, counters, RNG). Calling train() again with
the same inputs resumes after the last saved epoch. Batch order depends only on
(seed, epoch), so a resumed run follows the same path as an uninterrupted one.
checkpoint_every_seconds > 0 saves less often (a save writes the weights and
optimiser state, which can take a while for a large first layer); an
interruption then loses at most that much training. A `deadline`
(time.time() value) makes it save and return after the epoch in progress,
with History.completed = False.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .checkpoint import DEFAULT_MAX_FILE_MB, TrainingCheckpoint
from .config import HyperParams
from .network import csr_batch, iter_batches, nn, sparse_grad_is_supported, torch

IGNORE = -1


@dataclass
class History:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[List[float]] = field(default_factory=list)   # per epoch, per level
    lr: List[float] = field(default_factory=list)
    epoch_seconds: List[float] = field(default_factory=list)
    best_epoch: Optional[int] = None                            # 1-based
    best_score: Optional[float] = None
    stopped_early: bool = False
    completed: bool = True
    resumed_from_epoch: Optional[int] = None

    @property
    def epochs_run(self) -> int:
        return len(self.train_loss)

    def to_frame(self, level_columns: Sequence[str]):
        import pandas as pd

        rows = []
        for i in range(self.epochs_run):
            r = {"epoch": i + 1, "train_loss": self.train_loss[i], "val_loss": self.val_loss[i],
                 "lr": self.lr[i], "seconds": self.epoch_seconds[i]}
            for d, col in enumerate(level_columns):
                r[f"val_acc L{d + 1}"] = self.val_acc[i][d] if self.val_acc[i] else float("nan")
            rows.append(r)
        return pd.DataFrame(rows)

    def summary(self) -> Dict[str, Any]:
        return {"best_epoch": self.best_epoch, "epochs_run": self.epochs_run,
                "stopped_early": self.stopped_early, "completed": self.completed,
                "train_seconds": float(sum(self.epoch_seconds)),
                "best_score": self.best_score}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _Optimizers:
    def __init__(self, model, hp: HyperParams):
        sparse_params = [p for p in model.sparse_parameters() if p.requires_grad] if hp.sparse_grad else []
        if sparse_params:
            ok, msg = sparse_grad_is_supported()
            if not ok:
                raise RuntimeError(f"sparse gradients are not supported by this torch build ({msg}); "
                                   "set sparse_grad = False")
        sparse_ids = {id(p) for p in sparse_params}
        # weight decay on the dense Linear weights only - not on biases, BatchNorm, or the
        # EmbeddingBag table (which SparseAdam cannot decay anyway; kept consistent when
        # sparse_grad is off)
        no_decay_ids = {id(p) for p in model.first.parameters()}
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in sparse_ids:
                continue
            (no_decay if (id(p) in no_decay_ids or p.ndim < 2) else decay).append(p)
        self.dense = torch.optim.AdamW([{"params": decay, "weight_decay": hp.weight_decay},
                                        {"params": no_decay, "weight_decay": 0.0}], lr=hp.learning_rate)
        self.sparse = torch.optim.SparseAdam(sparse_params, lr=hp.learning_rate) if sparse_params else None

    def zero_grad(self):
        self.dense.zero_grad(set_to_none=True)
        if self.sparse:
            self.sparse.zero_grad(set_to_none=True)

    def step(self):
        self.dense.step()
        if self.sparse:
            self.sparse.step()

    def sync_lr(self):
        lr = self.dense.param_groups[0]["lr"]
        for g in self.dense.param_groups:
            g["lr"] = lr
        if self.sparse:
            for g in self.sparse.param_groups:
                g["lr"] = lr

    @property
    def lr(self) -> float:
        return float(self.dense.param_groups[0]["lr"])

    def state_dict(self):
        return {"dense": self.dense.state_dict(), "sparse": self.sparse.state_dict() if self.sparse else None}

    def load_state_dict(self, sd):
        self.dense.load_state_dict(sd["dense"])
        if self.sparse and sd.get("sparse") is not None:
            self.sparse.load_state_dict(sd["sparse"])


def _signature(model, hp: HyperParams, X_train, Y_train, Y_val) -> str:
    """Identifies model shape, hyperparameters and the exact training/validation data."""
    h = hashlib.sha1()
    h.update(";".join(f"{k}:{tuple(v.shape)}" for k, v in model.state_dict().items()).encode())
    h.update(hp.training_key().encode())
    for arr in (Y_train, X_train.indptr, X_train.indices, Y_val if Y_val is not None else np.zeros(0)):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()[:16]


def _cpu_state(model) -> Dict[str, Any]:
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


def _run_epoch(model, X, Y, hp, criterion, device, weights, optimizers=None, seed=0):
    """One pass; trains when optimizers is given.

    Returns (loss, per-level accuracy). Training loss is the row-weighted mean of
    the batch losses; validation loss is exact: per level, summed cross-entropy
    over the non-ignored targets divided by their count, then weighted.
    """
    training = optimizers is not None
    model.train(training)
    n = X.shape[0]
    n_levels = Y.shape[1]
    total_loss, seen = 0.0, 0
    loss_sum = np.zeros(n_levels)
    loss_cnt = np.zeros(n_levels)
    correct = np.zeros(n_levels)
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for rows in iter_batches(n, hp.batch_size, shuffle=training, seed=seed, no_singletons=training):
            x = csr_batch(X, rows, device)
            y = torch.from_numpy(Y[rows]).to(device)
            logits = model(x)
            if training:
                loss = 0.0
                for d, lg in enumerate(logits):
                    if (y[:, d] != IGNORE).any():
                        loss = loss + weights[d] * criterion(lg, y[:, d])
                optimizers.zero_grad()
                if torch.is_tensor(loss):
                    loss.backward()
                    optimizers.step()
                    total_loss += float(loss.detach()) * len(rows)
                seen += len(rows)
            else:
                for d, lg in enumerate(logits):
                    t = y[:, d]
                    k = int((t != IGNORE).sum())
                    if k:
                        loss_sum[d] += float(nn.functional.cross_entropy(
                            lg, t, ignore_index=IGNORE, label_smoothing=hp.label_smoothing, reduction="sum"))
                        loss_cnt[d] += k
                    correct[d] += float((lg.argmax(dim=1) == t).sum())   # unseen classes (-1) count as wrong
                seen += len(rows)
    if training:
        return total_loss / max(seen, 1), []
    per_level = np.where(loss_cnt > 0, loss_sum / np.maximum(loss_cnt, 1), 0.0)
    val_loss = float(sum(w * l for w, l in zip(weights, per_level)))
    return val_loss, list(correct / max(seen, 1))


def train(model, X_train, Y_train, X_val, Y_val, hp: HyperParams, device,
          checkpoint_dir: Optional[Path] = None, deadline: Optional[float] = None,
          max_file_mb: int = DEFAULT_MAX_FILE_MB, checkpoint_every_seconds: float = 0.0,
          verbose: bool = True,
          on_epoch: Optional[Callable[[int, Dict[str, float]], None]] = None) -> History:
    """Train `model` in place; returns its History (best weights restored if completed)."""
    set_seed(hp.seed)
    model.to(device)
    n_levels = Y_train.shape[1]
    weights = list(hp.level_loss_weights) if hp.level_loss_weights else [1.0] * n_levels
    if len(weights) != n_levels:
        raise ValueError(f"level_loss_weights has {len(weights)} entries for {n_levels} levels")
    criterion = nn.CrossEntropyLoss(label_smoothing=hp.label_smoothing, ignore_index=IGNORE)
    optim = _Optimizers(model, hp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim.dense, mode="min", factor=hp.scheduler_factor, patience=hp.scheduler_patience)
    has_val = X_val is not None and X_val.shape[0] > 0
    use_loss = hp.early_stopping_metric == "val_loss"

    hist = History()
    best_state = None
    best = float("inf") if use_loss else -float("inf")
    bad_epochs, start_epoch, finished = 0, 1, False
    sig = _signature(model, hp, X_train, Y_train, Y_val if has_val else None)
    ckpt = TrainingCheckpoint(checkpoint_dir, max_file_mb) if checkpoint_dir else None

    if ckpt is not None and ckpt.exists():
        st = ckpt.state()
        if st.get("signature") != sig:
            raise RuntimeError(
                f"The checkpoint in {checkpoint_dir} was saved for a different model or data "
                "(signature mismatch). Delete that folder to start this fold again.")
        model.load_state_dict(ckpt.load_part("model"))
        opt_state = ckpt.load_part("optim")
        optim.load_state_dict(opt_state["optim"])
        scheduler.load_state_dict(opt_state["scheduler"])
        torch.set_rng_state(opt_state["rng_torch"])
        if torch.cuda.is_available() and opt_state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(opt_state["rng_cuda"])
        if "best" in st.get("parts", {}):
            best_state = ckpt.load_part("best")
        h = st["history"]
        hist = History(**{k: v for k, v in h.items() if k in History.__dataclass_fields__})
        best = st["best"]
        bad_epochs = st["bad_epochs"]
        finished = st["finished"]
        start_epoch = st["epoch"] + 1
        hist.resumed_from_epoch = st["epoch"]
        hist.completed = True
        if verbose:
            print(f"    resuming after epoch {st['epoch']}" + (" (already finished)" if finished else ""))

    last_best_saved = hist.best_epoch
    last_save = time.time()
    for epoch in range(start_epoch, (0 if finished else hp.max_epochs) + 1):
        t0 = time.time()
        tr_loss, _ = _run_epoch(model, X_train, Y_train, hp, criterion, device, weights, optim,
                                seed=hp.seed * 100003 + epoch)
        if has_val:
            va_loss, va_acc = _run_epoch(model, X_val, Y_val, hp, criterion, device, weights)
        else:
            va_loss, va_acc = tr_loss, [float("nan")] * n_levels
        scheduler.step(va_loss)
        optim.sync_lr()
        secs = time.time() - t0
        hist.train_loss.append(tr_loss)
        hist.val_loss.append(va_loss)
        hist.val_acc.append([float(a) for a in va_acc])
        hist.lr.append(optim.lr)
        hist.epoch_seconds.append(secs)

        score = va_loss if use_loss else (va_acc[-1] if has_val else -tr_loss)
        improved = score < best - 1e-6 if use_loss else score > best + 1e-6
        if improved:
            best, bad_epochs = score, 0
            best_state = _cpu_state(model)
            hist.best_epoch, hist.best_score = epoch, float(score)
        else:
            bad_epochs += 1
        if verbose:
            acc_txt = " ".join(f"L{d + 1}={a:.4f}" for d, a in enumerate(va_acc))
            print(f"    epoch {epoch:>3}  train_loss {tr_loss:.4f}  val_loss {va_loss:.4f}  val_acc {acc_txt}"
                  f"  lr {optim.lr:.2g}  {secs:.0f}s" + ("  *" if improved else ""))
        if on_epoch is not None:
            on_epoch(epoch, {"train_loss": tr_loss, "val_loss": va_loss, "lr": optim.lr,
                             **{f"val_acc L{d + 1}": a for d, a in enumerate(va_acc)}})

        stop = bad_epochs >= hp.patience
        hist.stopped_early = hist.stopped_early or stop
        done = stop or epoch >= hp.max_epochs
        out_of_time = deadline is not None and time.time() >= deadline and not done
        if ckpt is not None and (done or out_of_time or time.time() - last_save >= checkpoint_every_seconds):
            parts = {"model": model.state_dict(),
                     "optim": {"optim": optim.state_dict(), "scheduler": scheduler.state_dict(),
                               "rng_torch": torch.get_rng_state(),
                               "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
            keep, alias = {}, {}
            if best_state is not None:
                if improved:                       # best == current weights: point at the model files
                    alias["best"] = "model"
                    last_best_saved = hist.best_epoch
                elif hist.best_epoch != last_best_saved:
                    parts["best"] = best_state
                    last_best_saved = hist.best_epoch
                else:
                    keep["best"] = "best"
            hstate = asdict(hist)
            ckpt.save(parts, {"signature": sig, "epoch": epoch, "finished": done, "history": hstate,
                              "best": best, "bad_epochs": bad_epochs}, keep=keep, alias=alias)
            last_save = time.time()
        if done:
            break
        if out_of_time:
            hist.completed = False
            if verbose:
                print(f"    time budget reached after epoch {epoch}; progress saved")
            return hist

    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def predict_logits(model, X, device, batch_size: int = 4096) -> List[np.ndarray]:
    """Per-level logits (float32 numpy) for every row of X, in order (preallocated)."""
    model.eval()
    model.to(device)
    n = X.shape[0]
    out = [np.empty((n, h.out_features), dtype=np.float32) for h in model.heads]
    for rows in iter_batches(n, batch_size, shuffle=False, seed=0):
        for d, o in enumerate(model(csr_batch(X, rows, device))):
            out[d][rows] = o.detach().to("cpu").numpy()
    return out
