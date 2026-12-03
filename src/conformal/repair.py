"""The repair: class-wise conformal thresholds from a natural prior plus a few labelled target images.

Prior for a target condition: the clean calibration set plus every *other* natural condition (the target is left
out). For the no-shift control, every natural condition. The prior carries total weight n0 per class; each labelled
target pixel weighs 1 (see class_conditional.SortedPrior). n0 is either fixed or chosen per target by 2-fold
cross-fitting over the labelled images.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..data.pixels import Pixels
from ..evaluation.coverage import class_coverage
from .class_conditional import SortedPrior


def leave_one_out_prior(source: Pixels, domains: dict[str, Pixels | None], target: str) -> list[Pixels]:
    """The prior's parts: the source plus every domain except the target."""
    return [source] + [d for c, d in domains.items() if c != target and d is not None]


def sorted_prior(parts: list[Pixels], num_classes: int) -> SortedPrior:
    return SortedPrior(np.concatenate([p.s for p in parts]), np.concatenate([p.gt for p in parts]), num_classes)


def repair_thresholds(s_lab: np.ndarray, y_lab: np.ndarray, prior: SortedPrior, n0: float, alpha: float) -> np.ndarray:
    return prior.thresholds(s_lab, y_lab, n0, alpha)


def _class_short(x: Pixels, mask, q, alpha, min_px):
    cc = class_coverage(x.gt[mask], x.s[mask], q)
    return np.where(cc.n >= min_px, np.maximum(0.0, 100 * (1 - alpha) - 100 * cc.cov), np.nan)


def choose_prior_weight(x: Pixels, lab_mask: np.ndarray, prior: SortedPrior, grid: list[float], alpha: float,
                        rng: np.random.Generator, min_px_cv: int = 50, tie: float = 0.25, min_px_class: int = 200):
    """Cross-fitted prior weight. Split the labelled images in two; fit on one half, measure the per-class shortfall
    on the other, and back. Pick the largest weight within `tie` points of the best mean shortfall (a larger weight
    gives smaller sets at equal coverage). Returns (domain weight, per-class weights (K,), mean shortfall per weight).
    """
    K = prior.K
    imgs = rng.permutation(np.unique(x.img[lab_mask]))
    halves = [imgs[: len(imgs) // 2], imgs[len(imgs) // 2:]]
    tot, cnt = np.zeros((len(grid), K)), np.zeros((len(grid), K))
    for a, b in [(0, 1), (1, 0)]:
        fa, fb = np.isin(x.img, halves[a]), np.isin(x.img, halves[b])
        if not fa.any() or not fb.any():
            continue
        for i, n0 in enumerate(grid):
            cs = _class_short(x, fb, prior.thresholds(x.s[fa], x.gt[fa], n0, alpha), alpha, min_px_cv)
            ok = np.isfinite(cs)
            tot[i, ok] += cs[ok]
            cnt[i, ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # weights never evaluated give nan, handled below
        per_class = tot / cnt
        dom = np.nanmean(per_class, 1)
    default = 25 if 25 in grid else grid[len(grid) // 2]
    if not np.isfinite(dom).any():
        return default, np.full(K, default), dom

    def pick(v):
        best = np.nanmin(v)
        return grid[max(i for i in range(len(grid)) if np.isfinite(v[i]) and v[i] <= best + tie)]

    n0_dom = pick(dom)
    n_lab = np.bincount(x.gt[lab_mask], minlength=K)
    n0_cls = np.array([pick(per_class[:, k]) if n_lab[k] >= min_px_class and np.isfinite(per_class[:, k]).any()
                       else n0_dom for k in range(K)])
    return n0_dom, n0_cls, dom


def repair_thresholds_per_class(s_lab, y_lab, prior: SortedPrior, n0_cls: np.ndarray, alpha: float) -> np.ndarray:
    """Variant with one prior weight per class."""
    q = np.full(prior.K, np.inf)
    for v in np.unique(n0_cls):
        qv = prior.thresholds(s_lab, y_lab, float(v), alpha)
        q[n0_cls == v] = qv[n0_cls == v]
    return q
