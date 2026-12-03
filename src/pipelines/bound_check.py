"""Appendix "How tight the bound is on data", and the label-budget share of section 6.

  image_bound   Theorem (image level): with the real prior worth W images and m = 20 labelled target images, the expected
                miss rate of a test image's class-k pixels is at most alpha + lam * max(R_hat - R_G, 0) at the threshold,
                lam = W / (W + n_k + 1), n_k the labelled images with the class, R_G the prior's image-level risk curve
                and R_hat the target's (all target images stand in for the population). Observed: mean over the
                unlabelled test images of the uncovered share of the class.
  pixel_bound   the pixel version (needs exchangeable pixels, which image clustering breaks), with the pixel-level
                repair (prior weight 25): predicted excess lam * max(G - F, 0) against the observed shortfall
  budget_binding   share of scored (target, class) pairs where m random labelled images hold fewer than
                ceil(1 / alpha) - 1 images with the class (exact, hypergeometric), so every valid rule must output
                the full label set

"""
from __future__ import annotations

import numpy as np

from ..conformal.class_conditional import SortedPrior
from ..conformal.risk_control import PriorCRC
from ..conformal.theory import p_budget_binds
from ..data.pixels import K, load_pixels
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name


def _risk(s, gt, img, k, th, min_px_img):
    """Mean over images with >= min_px_img class-k pixels of the uncovered share at th; and the number of images."""
    m = gt == k
    if not m.any():
        return np.nan, 0
    im, miss = img[m], (s[m] > th).astype(float)
    n, u = np.bincount(im), np.bincount(im, weights=miss)
    ok = n >= min_px_img
    return (float((u[ok] / n[ok]).mean()) if ok.any() else np.nan), int(ok.sum())


def _load(run_dir):
    C = config.conditions()
    return load_pixels(run_dir, C["source"]), {c: load_pixels(run_dir, c) for c in C["natural"]}


def image_bound(run_dir, alpha: float, W: float, m: int, draws: int, min_px_img: int, min_imgs: int) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(f"{run}_bound_img")
    src, data = _load(run_dir)
    rows = []
    for cond in C["natural"]:
        x = data[cond]
        if x is None:
            continue
        envs = [src] + [data[c] for c in C["natural"] if c != cond and data[c] is not None]
        prior = PriorCRC([(e.s, e.gt, e.img) for e in envs], K, min_px_img)
        for d in range(draws):
            lab = rng.choice(x.n_images, m, replace=False)
            lm = np.isin(x.img, lab); tm = ~lm
            _, li = np.unique(x.img[lm], return_inverse=True)
            _, ti = np.unique(x.img[tm], return_inverse=True)
            q = prior.thresholds(x.s[lm], x.gt[lm], li, W, alpha)
            for k in range(K):
                if not np.isfinite(q[k]) or prior.total[k] == 0:
                    continue
                obs, nt = _risk(x.s[tm], x.gt[tm], ti, k, q[k], min_px_img)
                if nt < min_imgs:
                    continue
                pop, _ = _risk(x.s, x.gt, x.img, k, q[k], min_px_img)
                sp, suf = prior.tables[k]
                RG = suf[np.searchsorted(sp, q[k], "right")] / prior.total[k]
                _, nl = _risk(x.s[lm], x.gt[lm], li, k, q[k], min_px_img)
                lam = W / (W + nl + 1)
                rows.append(dict(run=run, cond=cond, draw=d, cls=k, lam=lam, gap=pop - RG,
                                 bound=100 * (alpha + lam * max(pop - RG, 0)), obs=100 * obs))
    return rows


def pixel_bound(run_dir, alpha: float, n0: float, m: int, draws: int, min_px: int) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(f"{run}_bound")
    src, data = _load(run_dir)
    rows = []
    for cond in C["natural"]:
        x = data[cond]
        if x is None:
            continue
        envs = [src] + [data[c] for c in C["natural"] if c != cond and data[c] is not None]
        prior = SortedPrior(np.concatenate([e.s for e in envs]), np.concatenate([e.gt for e in envs]), K)
        tsorted = [np.sort(x.s[x.gt == k]) for k in range(K)]
        for d in range(draws):
            lm = np.isin(x.img, rng.choice(x.n_images, m, replace=False)); tm = ~lm
            q = prior.thresholds(x.s[lm], x.gt[lm], n0, alpha)
            q = np.where(np.isfinite(q), q, np.inf)
            gt, s = x.gt[tm], x.s[tm]
            n = np.bincount(gt, minlength=K)
            cov = np.bincount(gt, weights=(s <= q[gt]).astype(float), minlength=K) / np.maximum(n, 1)
            nl = np.bincount(x.gt[lm], minlength=K)
            for k in range(K):
                ps = prior.per_class[k]
                if n[k] < min_px or not np.isfinite(q[k]) or len(ps) == 0:
                    continue
                G = np.searchsorted(ps, q[k], "right") / len(ps)
                F = np.searchsorted(tsorted[k], q[k], "right") / len(tsorted[k])
                lam = n0 / (n0 + nl[k] + 1)
                rows.append(dict(run=run, cond=cond, draw=d, cls=k, n_lab=int(nl[k]), lam=lam, delta=G - F,
                                 pred=100 * lam * max(G - F, 0), obs=max(0.0, 100 * (1 - alpha) - 100 * cov[k]),
                                 signed=100 * (1 - alpha) - 100 * cov[k]))
    return rows


def budget_binding(run_dir, budgets: list[int], alphas: list[float], min_px_img: int, min_imgs: int) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rows = []
    for cond in C["natural"]:
        x = load_pixels(run_dir, cond)
        if x is None:
            continue
        I = x.n_images
        Ik = (np.bincount(x.img * K + x.gt, minlength=I * K).reshape(I, K) >= min_px_img).sum(0)
        for m in budgets:
            for a in alphas:
                for k in range(K):
                    if Ik[k] >= min_imgs + m:
                        rows.append(dict(run=run, cond=cond, m=m, alpha=a, cls=k, I=I, Ik=int(Ik[k]),
                                         p_binds=p_budget_binds(I, int(Ik[k]), m, a)))
    return rows
