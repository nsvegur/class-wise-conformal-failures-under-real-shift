"""Appendix "The repair: further results", pseudo-labels: the majority vote of the other models used in place of the
target's labels.

At every sampled pixel of the target, the other models (helpers) vote; the class with most votes is the pseudo-label,
and class-wise thresholds are calibrated on the target's pixels with the pseudo-label as the true class (classes with
no pseudo-labelled pixels keep the clean threshold). Scored on all of the target's images against the true labels.

It is compared with two label-free rules: calibration on the clean plus Cityscapes-C
pixels ("syn"), and covariate reweighting of the clean pixels ("covw": a logistic domain classifier on the pixel's
log-probabilities and entropy, odds clipped at 20, a per-class weighted quantile whose test-point mass is the class's
mean weight). This "covw" is an approximate rule, not the exact weighted conformal rule of
src/pipelines/weighted_conformal.py. Pseudo-labels "help" in a model when they beat both rules (shortfall averaged
over the natural targets).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..conformal.class_conditional import mondrian_thresholds
from ..data.pixels import K, _stem, load_pixels
from ..evaluation.coverage import class_coverage, summarise
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name

CLIP, FIT_PX = 20.0, 60000


def _wthresholds(s, gt, w, alpha):
    q = np.full(K, np.inf)
    for k in range(K):
        m = gt == k
        if m.sum() == 0:
            continue
        v, ww = s[m], w[m]
        o = np.argsort(v); v, ww = v[o], ww[o]
        W = ww.sum()
        level = (1 - alpha) * (W + ww.mean()) / W
        if level >= 1:
            continue
        q[k] = v[min(np.searchsorted(np.cumsum(ww) / W, level), len(v) - 1)]
    return q


def _feats(x):
    lp = np.log(np.clip(x.p, 1e-8, 1))
    return np.hstack([lp, -(x.p * lp).sum(1, keepdims=True)])


def _covw(src, tgt, rng, alpha):
    a, b = _feats(src), _feats(tgt)
    ia = rng.choice(len(a), min(FIT_PX, len(a)), replace=False)
    ib = rng.choice(len(b), min(FIT_PX, len(b)), replace=False)
    X, y = np.vstack([a[ia], b[ib]]), np.r_[np.zeros(len(ia)), np.ones(len(ib))]
    pt = LogisticRegression(max_iter=500, C=1.0).fit(X, y).predict_proba(a)[:, 1]
    w = np.clip(pt / np.maximum(1 - pt, 1e-6), 0, CLIP)
    # two further subsamples (of a variant with image context, not reported) keep the random stream as in the paper
    rng.choice(len(a), min(FIT_PX, len(a)), replace=False); rng.choice(len(b), min(FIT_PX, len(b)), replace=False)
    return _wthresholds(src.s, src.gt, w, alpha)


def _majority(helper_dirs, cond, x):
    H = []
    for h in helper_dirs:
        f = f"{h}/{_stem(cond)}.npz"
        if os.path.exists(f):
            p = np.load(f)["pred"].astype(np.int64)
            H.append(np.where(p < K, p, K))
    if not H or len({len(h) for h in H}) != 1:
        return None
    H = np.stack(H)[:, x.idx]
    cnt = np.zeros((K + 1, H.shape[1]), np.int32)
    for h in H:
        cnt[h, np.arange(H.shape[1])] += 1
    return cnt[:K].argmax(0)


def pseudo_labels(run_dir, helper_dirs: list, alpha: float, min_px: int) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run)
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    helpers = [h for h in helper_dirs if run_name(h) != run]
    syn = [y for y in (load_pixels(run_dir, c) for c in C["synthetic"]) if y is not None]
    q_src = mondrian_thresholds(src.s, src.gt, K, alpha)
    q_syn = mondrian_thresholds(np.concatenate([src.s] + [y.s for y in syn]), np.concatenate([src.gt] + [y.gt for y in syn]), K, alpha)
    rows = []
    for cond in C["natural"] + [C["no_shift_control"]]:
        x = load_pixels(run_dir, cond)
        if x is None:
            continue
        meth = {"src": q_src, "syn": q_syn, "covw": _covw(src, x, rng, alpha)}
        pl = _majority(helpers, cond, x)
        if pl is not None:
            q_p = mondrian_thresholds(1 - x.p[np.arange(len(pl)), pl], pl, K, alpha)
            meth["pseudo"] = np.where(np.isfinite(q_p), q_p, q_src)
        for name, q in meth.items():
            q = np.where(np.isfinite(q), q, q_src)
            r = summarise(class_coverage(x.gt, x.s, q, 1 - x.p), alpha, min_px)
            rows.append(dict(run=run, cond=cond, method=name, helpers=len(helpers), classes=r["classes"],
                             lose_gt10=r["lose_gt10"], mean_under=r["mean_under"], set_size=r["set_size"],
                             pseudo_acc=float((pl == x.gt).mean()) if pl is not None else np.nan))
    return rows


def helps(df: pd.DataFrame, natural: list[str]) -> pd.DataFrame:
    """Per model: mean shortfall over the natural targets, and whether pseudo-labels beat both syn and covw."""
    p = df[df.cond.isin(natural)].pivot_table(index="run", columns="method", values="mean_under")
    p["helps"] = (p.pseudo < p.syn) & (p.pseudo < p.covw)
    return p
