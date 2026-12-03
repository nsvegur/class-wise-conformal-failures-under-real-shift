"""Section 6 baseline: weighted conformal prediction under covariate shift (Tibshirani et al., 2019), class-wise.

Label-free: a domain classifier separates calibration pixels from the target's unlabelled pixels; its odds estimate
the likelihood ratio w(x) = p_target(x) / p_cal(x). For class k, the threshold at a test pixel x is the weighted
(1 - alpha) quantile of the class-k calibration scores with weights w(x_i), plus mass w(x) at +infinity (the exact
rule of Tibshirani et al., so thresholds vary per test pixel). Under covariate shift, p_target(x | y = k) is
proportional to w(x) p_cal(x | y = k), so the class-wise version keeps its guarantee when w is exact.

Covariates are what the model computes: the log-probabilities of the pixel, alone ("pixel") or with the image's mean
probability vector as context ("context"). Calibration data: the clean set ("src") or the clean set plus the other
real test sets ("prior", the repair's prior without labels).

Output: one row per model, target and method with the shortfall summaries of evaluation.coverage.summarise, on all of
the target's images (no labels are used, so there is no labelled subset to hold out).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..data.pixels import K, Pixels, concat, load_pixels
from ..evaluation.coverage import ClassCoverage, summarise
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name

FIT_PIXELS = 50_000  # per side, for the domain classifier
CLIP_QUANTILE = 0.999  # weights above this quantile of the calibration weights are clipped


def _features(x: Pixels, context: bool) -> np.ndarray:
    lp = np.log(np.clip(x.p, 1e-6, 1))
    if not context:
        return lp
    I = x.n_images
    mean = np.zeros((I, x.p.shape[1]))
    np.add.at(mean, x.img, x.p)
    mean /= np.maximum(np.bincount(x.img, minlength=I), 1)[:, None]
    return np.hstack([lp, np.log(np.clip(mean[x.img], 1e-6, 1))])


def likelihood_ratio(f_cal: np.ndarray, f_tgt: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Estimated p_target / p_cal at the calibration and target pixels (logistic domain classifier)."""
    ic = rng.choice(len(f_cal), min(FIT_PIXELS, len(f_cal)), replace=False)
    it = rng.choice(len(f_tgt), min(FIT_PIXELS, len(f_tgt)), replace=False)
    X = np.vstack([f_cal[ic], f_tgt[it]])
    z = np.r_[np.zeros(len(ic)), np.ones(len(it))]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, z)
    prior_odds = len(ic) / len(it)
    odds = lambda f: np.exp(clf.decision_function((f - mu) / sd)) * prior_odds
    w_cal, w_tgt = odds(f_cal), odds(f_tgt)
    cap = np.quantile(w_cal, CLIP_QUANTILE)
    return np.minimum(w_cal, cap), np.minimum(w_tgt, cap)


def weighted_class_thresholds(s_cal, y_cal, w_cal, w_test, alpha) -> np.ndarray:
    """(n_test, K) thresholds: per class, the smallest calibration score whose cumulative weight reaches
    (1 - alpha)(W_k + w_test); +inf where that level is out of reach."""
    q = np.full((len(w_test), K), np.inf)
    for k in range(K):
        m = y_cal == k
        if not m.any():
            continue
        o = np.argsort(s_cal[m], kind="stable")
        s_k, cw = s_cal[m][o], np.cumsum(w_cal[m][o])
        need = (1 - alpha) * (cw[-1] + w_test)
        j = np.searchsorted(cw, need * (1 - 1e-12))
        ok = j < len(s_k)
        q[ok, k] = s_k[j[ok]]
    return q


def _coverage(x: Pixels, q: np.ndarray) -> ClassCoverage:
    n = np.bincount(x.gt, minlength=K).astype(float)
    hit = x.s <= q[np.arange(len(x.gt)), x.gt]
    c = np.bincount(x.gt, weights=hit.astype(float), minlength=K)
    sizes = ((1 - x.p) <= q).sum(1)
    single = sizes == 1
    return ClassCoverage(c / np.maximum(n, 1), n, float(sizes.mean()), float(single.mean()),
                         float(hit[single].mean()) if single.any() else np.nan)


def weighted_conformal(run_dir, alpha: float, min_px: int) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    targets = C["natural"] + [C["no_shift_control"]]
    data = {c: load_pixels(run_dir, c) for c in targets}
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None:
            continue
        others = [data[c] for c in C["natural"] if c != cond and data[c] is not None]
        cals = {"src": src, "prior": concat([src] + others)}
        for cal_name, cal in cals.items():
            for ctx in (False, True):
                name = f"wcp_{cal_name}_{'context' if ctx else 'pixel'}"
                # context features need image indices that are distinct across the pooled sets
                f_cal = (np.vstack([_features(p, ctx) for p in ([src] + others)]) if cal_name == "prior"
                         else _features(cal, ctx))
                w_cal, w_tgt = likelihood_ratio(f_cal, _features(x, ctx), rng_for(run, cond, name))
                q = weighted_class_thresholds(cal.s, cal.gt, w_cal, w_tgt, alpha)
                ess = w_cal.sum() ** 2 / (w_cal ** 2).sum() / len(w_cal)
                rows.append(dict(run=run, cond=cond, method=name, ess_share=float(ess),
                                 **summarise(_coverage(x, q), alpha, min_px)))
            # unweighted reference on the same evaluation pixels
            q0 = weighted_class_thresholds(cal.s, cal.gt, np.ones(len(cal.s)), np.ones(len(x.s)), alpha)
            rows.append(dict(run=run, cond=cond, method=f"unweighted_{cal_name}", ess_share=1.0,
                             **summarise(_coverage(x, q0), alpha, min_px)))
    return rows
