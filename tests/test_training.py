"""Network, training, checkpoint/resume and save/load. Needs torch:
run on Databricks with  !python -m pytest -q ../tests
"""

import time

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from nnclassifier.config import HyperParams  # noqa: E402

LEVELS = ["L1", "L2", "L3"]
WORDS = {"A1a": "WRENCH BOXEND", "A1b": "WRENCH TORQUE", "A2a": "SAW BLADE",
         "B1a": "GLOVE NITRILE", "B1b": "GLOVE LEATHER", "C1a": "GLASSES SAFETY"}
PARENT = {"A1a": ("A", "A1"), "A1b": ("A", "A1"), "A2a": ("A", "A2"),
          "B1a": ("B", "B1"), "B1b": ("B", "B1"), "C1a": ("C", "C1")}


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    leaves = list(WORDS)
    rows = []
    for i in range(n):
        leaf = leaves[i % len(leaves)]
        extra = rng.choice(["HEAVY", "DUTY", "KIT", "PRO", "<SIZE>IN"], 2)
        rows.append({"ID": f"I{i:05d}", "text": f"{WORDS[leaf]} {' '.join(extra)}",
                     "L1": PARENT[leaf][0], "L2": PARENT[leaf][1], "L3": leaf})
    return pd.DataFrame(rows)


def _hp(**kw):
    base = dict(vectorizer_kind="count", min_df=1, max_df=1.0, stop_words=None, hidden_dims=(16, 8),
                batch_size=64, max_epochs=6, patience=10, learning_rate=0.01, seed=7,
                prediction_mode="conditional", rare_path_threshold=1, ngram_range=(1, 2))
    base.update(kw)
    return HyperParams(**base)


def _fit(hp, ckpt=None, deadline=None):
    from nnclassifier.model import NNClassifier

    torch.set_num_threads(1)
    df = _data()
    tr, va = df.iloc[:500], df.iloc[500:]
    clf = NNClassifier(LEVELS, hp, device="cpu")
    hist = clf.fit(tr["text"], tr[LEVELS], va["text"], va[LEVELS], checkpoint_dir=ckpt,
                   deadline=deadline, verbose=False)
    return clf, hist, va


def test_sparse_linear_equals_dense_matmul():
    from nnclassifier.network import SparseLinear, csr_batch
    import scipy.sparse as sp

    X = sp.random(20, 30, density=0.2, random_state=0, format="csr").astype(np.float32)
    layer = SparseLinear(30, 5)
    out = layer(*csr_batch(X, np.arange(20), "cpu")).detach().numpy()
    W = layer.weight.weight.detach().numpy()
    b = layer.bias.detach().numpy()
    np.testing.assert_allclose(out, X.toarray() @ W + b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("sparse_grad", [True, False])
def test_learns_the_toy_problem(sparse_grad):
    clf, hist, va = _fit(_hp(sparse_grad=sparse_grad, max_epochs=15))
    assert hist.completed and hist.best_epoch is not None
    assert hist.train_loss[-1] < hist.train_loss[0]
    pred = clf.predict_frame(va["text"])
    assert (pred["Predicted L3"].to_numpy() == va["L3"].to_numpy()).mean() > 0.9
    # conditional / flattened confidences are proper probabilities over paths
    assert (pred["L1 Confidence"] <= 1 + 1e-9).all() and (pred["L1 Confidence"] >= pred["L3 Confidence"] - 1e-9).all()


def test_resume_gives_identical_result(tmp_path):
    hp = _hp(max_epochs=4)
    full, hist_full, va = _fit(hp)
    ckpt = tmp_path / "ckpt"
    _, h1, _ = _fit(hp, ckpt=ckpt, deadline=time.time())   # stops after epoch 1
    assert not h1.completed and h1.epochs_run == 1
    resumed, h2, _ = _fit(hp, ckpt=ckpt)
    assert h2.completed and h2.resumed_from_epoch == 1 and h2.epochs_run == 4
    np.testing.assert_allclose(h2.train_loss, hist_full.train_loss, rtol=1e-5)
    a = full.predict_frame(va["text"])
    b = resumed.predict_frame(va["text"])
    np.testing.assert_allclose(a["L3 Confidence"], b["L3 Confidence"], rtol=1e-5, atol=1e-6)


def test_sharded_object_roundtrip(tmp_path):
    from nnclassifier.checkpoint import read_object, write_object

    obj = {"w": torch.randn(600, 1000)}       # ~2.4 MB -> 3 shards of 1 MB
    meta = write_object(obj, tmp_path, "thing", max_file_mb=1)
    assert len(meta["files"]) == 3
    back = read_object(tmp_path, "thing")
    assert torch.equal(back["w"], obj["w"])


def test_save_and_load_model(tmp_path, monkeypatch):
    from nnclassifier import artifacts, paths
    from nnclassifier.cleaning import build_cleaner

    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path)
    clf, _, va = _fit(_hp())
    cleaner = build_cleaner("cleaning_method_20261015", english={"wrench", "glove"}, verbose=False)
    cleaner.vocabulary = {"WRENCH": 10}
    folder = tmp_path / "model_20260101_000000"
    artifacts.save_model(folder, clf, cleaner, lookup=None, training_metadata={"n_training_rows": 500})
    loaded = artifacts.load_model("model_20260101_000000", device="cpu")
    a, b = clf.predict_frame(va["text"]), loaded.clf.predict_frame(va["text"])
    assert a["Predicted L3"].equals(b["Predicted L3"])
    np.testing.assert_allclose(a["L3 Confidence"], b["L3 Confidence"], rtol=1e-6)
