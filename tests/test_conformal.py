"""Tests for the conformal methods: thresholds, the weighted repair, risk control, baselines and the theory checks."""
import numpy as np
import pytest

from src.analysis.decomposition import decompose
from src.conformal.baselines import han_min_images, han_pac
from src.conformal.class_conditional import SortedPrior, mondrian_thresholds, weighted_thresholds
from src.conformal.marginal import conformal_quantile
from src.conformal.risk_control import PriorCRC, fit_crc
from src.conformal.theory import min_labelled_images

K = 4


def test_conformal_quantile_rank():
    s = np.arange(1, 10) / 10  # n = 9 -> rank ceil(10 * 0.9) = 9
    assert conformal_quantile(s, 0.1) == pytest.approx(0.9)
    assert conformal_quantile(s[:5], 0.1) == np.inf  # rank 6 > n


def test_mondrian_coverage_exchangeable():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(300):
        y = rng.integers(0, K, 400)
        s = rng.beta(1 + y, 3, 400)
        q = mondrian_thresholds(s[:200], y[:200], K, 0.1)
        covs.append([(s[200:][y[200:] == k] <= q[k]).mean() for k in range(K)])
    assert np.all(np.mean(covs, 0) >= 0.88)


def test_sorted_prior_matches_reference():
    rng = np.random.default_rng(1)
    for _ in range(50):
        ps, py = rng.random(300), rng.integers(0, K, 300)
        s, y = rng.random(40), rng.integers(0, K, 40)
        n0 = float(rng.choice([5, 25, 100]))
        a = weighted_thresholds(s, y, ps, py, n0, K, 0.1)
        b = SortedPrior(ps, py, K).thresholds(s, y, n0, 0.1)
        np.testing.assert_allclose(a, b)


def test_weighted_reduces_to_plain_without_prior():
    rng = np.random.default_rng(2)
    s, y = rng.random(500), rng.integers(0, K, 500)
    a = SortedPrior(np.zeros(0), np.zeros(0, int), K).thresholds(s, y, 0.0, 0.1)
    np.testing.assert_allclose(a, mondrian_thresholds(s, y, K, 0.1))


def test_label_shift_has_no_confusion_part():
    rng = np.random.default_rng(3)
    Cs = rng.dirichlet(np.ones(K) * 0.3 + np.eye(K)[0] * 0, size=K) * 0.3 + np.eye(K) * 0.7
    pi_s, pi_t = rng.dirichlet(np.ones(K)), rng.dirichlet(np.ones(K))
    S = 1e7 * pi_s[:, None] * Cs
    T = 1e7 * pi_t[:, None] * Cs
    out = decompose(S, T, min_gap=0.0)
    assert abs(out["conf_part"]) < 1e-4


def test_han_full_set_below_boundary():
    m = han_min_images(19, 0.1)
    assert m == 63
    s, y = np.random.default_rng(4).random(m - 1), np.zeros(m - 1, int)
    assert np.isinf(han_pac(s, y, 19, 0.1)[0])
    assert min_labelled_images(0.1) == 9


def test_crc_controls_image_risk():
    rng = np.random.default_rng(5)
    risks = []
    for _ in range(200):
        parts = []
        for _ in range(2):
            img = np.repeat(np.arange(60), 20)
            y = rng.integers(0, 2, len(img))
            s = rng.random(len(img)) * (1 + 0.5 * (img % 3 == 0))
            parts.append((s, y, img))
        q = fit_crc([(parts[0][0], parts[0][1], parts[0][2], np.ones(60))], 2, 0.1, 5)
        s, y, img = parts[1]
        miss = [(s[(img == i) & (y == 0)] > q[0]).mean() for i in range(60)]
        risks.append(np.mean(miss))
    assert np.mean(risks) <= 0.11


def test_prior_crc_zero_weight_equals_target_only():
    rng = np.random.default_rng(6)
    img = np.repeat(np.arange(40), 30); y = rng.integers(0, 2, len(img)); s = rng.random(len(img))
    pimg = np.repeat(np.arange(30), 30); py = rng.integers(0, 2, len(pimg)); ps = rng.random(len(pimg))
    a = PriorCRC([(ps, py, pimg)], 2, 5).thresholds(s, y, img, 0.0, 0.1)
    b = fit_crc([(s, y, img, np.ones(40))], 2, 0.1, 5)
    np.testing.assert_allclose(a, b)


def test_randomised_aps_and_raps():
    from src.conformal.scores import randomised_aps_all, raps_all
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(5), 200).astype(np.float32)
    u = rng.random((200, 1)).astype(np.float32)
    a = randomised_aps_all(p, u)
    top = p.argmax(1)
    assert np.allclose(a[np.arange(200), top], u[:, 0] * p[np.arange(200), top], atol=1e-6)  # nothing ranked above
    assert np.all(a <= 1 + 1e-6) and np.all(a >= 0)
    r = raps_all(p, u, lam=0.5, k_reg=1)
    assert np.allclose(r[np.arange(200), top], a[np.arange(200), top])  # rank 1: no penalty


def test_certified_crc_index_matches_risk_rule():
    from src.conformal.certified import crc_index
    rng = np.random.default_rng(1)
    G = 50
    cal = np.sort(rng.random((30, G)), 1)[:, ::-1]  # loss curves decreasing in the threshold index
    j = crc_index(np.zeros((1, G)), np.zeros(1), cal, 0.1, G)
    ok = (cal.sum(0) + 1) / (len(cal) + 1) <= 0.1
    assert j == (int(np.flatnonzero(ok)[0]) if ok.any() else G)


def test_image_region_stats():
    from src.analysis.regions import image_region_stats
    pred = np.zeros((20, 20), np.uint8); pred[:, 10:] = 1
    gt = np.zeros((20, 20), np.uint8); gt[:, 10:] = 2  # the right half is one wholly wrong segment
    gt[0, 0] = 255  # unlabelled
    s = image_region_stats(pred, gt, 19, min_seg=100)
    assert s == dict(n_lab=399, n_wrong=200, w_in=200, w_in400=0)


def test_single_class_sets():
    from src.evaluation.coverage import class_coverage
    y = np.array([0, 1, 1, 2])
    set_scores = np.array([[0.1, 0.9, 0.9], [0.2, 0.3, 0.9], [0.9, 0.95, 0.9], [0.9, 0.9, 0.1]])
    s = set_scores[np.arange(4), y]
    cc = class_coverage(y, s, np.array([0.5, 0.5, 0.5]), set_scores)
    # set sizes 1, 2, 0, 1: two single-class sets, both hold the true class
    assert cc.single_share == 0.5 and cc.single_cov == 1.0
