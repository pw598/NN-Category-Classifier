"""Path scoring from the heads' logits (numpy only - runs without torch)."""

import numpy as np
import pandas as pd
import pytest

from nnclassifier.hierarchy import PathIndex

LEVELS = ["L1", "L2", "L3"]
PATHS = [("A", "A1", "A1a"), ("A", "A1", "A1b"), ("A", "A2", "A2a"),
         ("B", "B1", "B1a"), ("B", "B1", "B1b"), ("B", "B1", "B1c"), ("C", "C1", "C1a")]


def _index():
    labels = pd.DataFrame(PATHS * 3, columns=LEVELS)
    idx = PathIndex(LEVELS)
    codes = idx.fit(labels)
    return idx, labels, codes


def _logits(idx, n=40, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n, k)) * 2 for k in idx.n_classes()]


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _prefix_tables(idx):
    """For each depth, the class table as tuples of labels (prefix) in code order."""
    out, prev = [], None
    for d, cls in enumerate(idx.classes_):
        names = []
        for p, lab in cls.itertuples(index=False):
            names.append((prev[p] if prev is not None else ()) + (lab,))
        out.append(names)
        prev = names
    return out


def test_codes_roundtrip_and_unseen():
    idx, labels, codes = _index()
    assert (idx.encode(labels) == codes).all()
    unseen = pd.DataFrame([("A", "A1", "ZZZ"), ("Q", "A1", "A1a")], columns=LEVELS)
    enc = idx.encode(unseen)
    assert enc[0, 0] >= 0 and enc[0, 1] >= 0 and enc[0, 2] == -1
    assert (enc[1] == -1).all()  # unknown root -> unknown below it too


@pytest.mark.parametrize("mode", ["independent", "conditional", "flattened"])
def test_joint_matches_brute_force(mode):
    idx, _, _ = _index()
    lg = _logits(idx)
    joint = idx.joint_log(lg, mode)
    tables = _prefix_tables(idx)
    paths = [tuple(r) for r in idx.valid_paths().itertuples(index=False)]
    expect = np.zeros((lg[0].shape[0], len(paths)))
    for j, p in enumerate(paths):
        if mode == "flattened":
            expect[:, j] = np.log(_softmax(lg[-1])[:, tables[-1].index(p)])
            continue
        for d in range(len(LEVELS)):
            col = tables[d].index(p[: d + 1])
            if mode == "independent":
                expect[:, j] += np.log(_softmax(lg[d])[:, col])
            else:  # conditional: softmax over the siblings of this prefix
                sib = [i for i, t in enumerate(tables[d]) if t[:-1] == p[:d]]
                expect[:, j] += np.log(_softmax(lg[d][:, sib])[:, sib.index(col)])
    np.testing.assert_allclose(joint, expect, rtol=1e-10, atol=1e-10)
    if mode != "independent":
        np.testing.assert_allclose(np.exp(joint).sum(axis=1), 1.0, rtol=1e-10)


@pytest.mark.parametrize("mode", ["independent", "conditional", "flattened"])
def test_confidence_and_margin(mode):
    idx, _, _ = _index()
    lg = _logits(idx, seed=3)
    best, conf, margin = idx.score(lg, mode)
    scores = np.exp(idx.joint_log(lg, mode))
    paths = idx.valid_paths()
    np.testing.assert_array_equal(best, scores.argmax(axis=1))
    for d in range(len(LEVELS)):
        prefix = paths[LEVELS[: d + 1]].astype(str).agg("|".join, axis=1).to_numpy()
        for i in range(scores.shape[0]):
            mass = pd.Series(scores[i]).groupby(prefix).sum()
            mine = prefix[best[i]]
            assert conf[i, d] == pytest.approx(mass[mine], rel=1e-9, abs=1e-12)
            rest = mass.drop(mine)
            assert margin[i, d] == pytest.approx(mass[mine] - (rest.max() if len(rest) else 0.0),
                                                 rel=1e-9, abs=1e-12)
    frame = idx.frame(best, conf, margin)
    assert list(frame.columns) == (["Predicted L1", "Predicted L2", "Predicted L3"]
                                   + [f"L{d} Confidence" for d in (1, 2, 3)]
                                   + [f"L{d} Margin" for d in (1, 2, 3)])
