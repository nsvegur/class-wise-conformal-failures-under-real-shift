"""Tests for the robustness and appendix analyses (recording split, error structure, consensus, bound check)."""
import numpy as np
import pytest

from src.analysis.consensus import majority_wrong
from src.analysis.matching import eta2
from src.conformal.theory import p_budget_binds
from src.pipelines.error_structure import NB, ErrorModel, _eta2, model_scores
from src.pipelines.robustness import split


def test_eta2_helpers_agree():
    rng = np.random.default_rng(0)
    g, e = rng.integers(0, 19, 2000), rng.random(2000) < 0.2
    assert _eta2(g, e.astype(float), k=19) == pytest.approx(eta2(g, e.astype(float), 19))


def test_error_model_recovers_its_own_profile():
    rng = np.random.default_rng(1)
    pred = rng.integers(0, 19, 20000)
    err = (rng.random(20000) < 0.02 + 0.04 * (pred % 5)).astype(float)
    b = np.zeros(len(pred), int)
    m = ErrorModel(pred, err, b)
    assert m.table.shape == (19 * (NB + 1),)
    oracle, raw, cor, rec = model_scores(m, pred, err, b, np.ones(len(pred)))
    assert rec == pytest.approx(1.0, abs=1e-6)  # fitted on the same pixels: recovers all explainable variance


def test_sequence_split_keeps_recordings_apart():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(20), 5)  # 20 recordings of 5 images
    lab, test = split(groups, len(groups), 12, rng, "sequence")
    assert len(lab) == 12 and not set(groups[lab]) & set(groups[test])
    lab, test = split(groups, len(groups), 12, rng, "random")
    assert len(lab) == 12 and len(test) == 88


def test_budget_binds():
    assert p_budget_binds(100, 50, 5, 0.1) == 1.0  # 5 images can never hold the 9 a guarantee needs
    assert p_budget_binds(100, 100, 20, 0.1) == 0.0
    assert p_budget_binds(100, 30, 50, 0.1) < p_budget_binds(100, 30, 20, 0.1)


def test_majority_wrong(tmp_path):
    gt = np.zeros((1, 20, 20), np.uint8)
    wrong = np.zeros((1, 20, 20), np.uint8); wrong[0, :, :10] = 1  # a 200-pixel region predicted as class 1
    for r, p in (("a", wrong), ("b", wrong), ("c", wrong), ("d", gt)):
        (tmp_path / r).mkdir()
        np.savez(tmp_path / r / "t.npz", pred=p, gt=gt)
    df = majority_wrong(str(tmp_path), ["a", "b", "c", "d"], "t", 2, min_seg=100, majority=2).set_index("run")
    assert df.loc["a", "wrong_segments"] == 1 and df.loc["a", "majority_wrong"] == 1  # b and c agree
    assert df.loc["d", "wrong_segments"] == 0
    df = majority_wrong(str(tmp_path), ["a", "b", "c", "d"], "t", 2, min_seg=100, majority=3)
    assert df.majority_wrong.sum() == 0
