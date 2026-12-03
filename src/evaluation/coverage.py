"""Class-wise coverage, set size and the shortfall summaries used throughout the paper."""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np

# Classes left out of every shortfall summary, e.g. CCU_EXCLUDE_CLASSES=0 drops bareland on land cover.
EXCLUDE = [int(c) for c in os.environ.get("CCU_EXCLUDE_CLASSES", "").split(",") if c.strip()]


@dataclass
class ClassCoverage:
    cov: np.ndarray       # (K,) share of pixels of class k whose true class is in the set
    n: np.ndarray         # (K,) pixels per class
    set_size: float       # mean number of classes in the set
    single_share: float = float("nan")  # share of pixels whose set holds exactly one class
    single_cov: float = float("nan")    # share of those pixels whose set holds the true class


def class_coverage(y: np.ndarray, s: np.ndarray, q: np.ndarray, set_scores: np.ndarray | None = None) -> ClassCoverage:
    """Coverage of thresholds q (K,). s: score of the true class; set_scores (n, K): scores of every class, for size."""
    K = len(q)
    n = np.bincount(y, minlength=K).astype(float)
    c = np.bincount(y, weights=(s <= q[y]).astype(float), minlength=K)
    if set_scores is None:
        return ClassCoverage(c / np.maximum(n, 1), n, np.nan)
    sizes = (set_scores <= q[None, :]).sum(1)
    single = sizes == 1
    single_cov = float((s[single] <= q[y[single]]).mean()) if single.any() else np.nan
    return ClassCoverage(c / np.maximum(n, 1), n, float(sizes.mean()), float(single.mean()), single_cov)


def summarise(cc: ClassCoverage, alpha: float, min_px: int) -> dict:
    """Shortfall summaries over classes with >= min_px pixels. Points are percentage points below 100(1 - alpha)."""
    ok = cc.n >= min_px
    ok[[c for c in EXCLUDE if c < len(ok)]] = False
    loss = 100 * (1 - alpha) - 100 * cc.cov[ok]
    if not ok.any():
        return dict(classes=0, lose_gt10=0, mean_under=np.nan, mean_abs_dev=np.nan, mean_cov=np.nan,
                    marg_cov=np.nan, set_size=cc.set_size, single_share=cc.single_share, single_cov=cc.single_cov)
    return dict(classes=int(ok.sum()), lose_gt10=int((loss > 10).sum()), mean_under=float(np.maximum(loss, 0).mean()),
                mean_abs_dev=float(np.abs(loss).mean()), mean_cov=float(100 * cc.cov[ok].mean()),
                marg_cov=float(100 * (cc.cov * cc.n).sum() / cc.n.sum()), set_size=cc.set_size,
                single_share=cc.single_share, single_cov=cc.single_cov)


def per_image_class_coverage(y, s, img, q, min_px_img: int, min_imgs: int):
    """Image-level coverage: per class, the mean over qualifying images (>= min_px_img pixels of the class) of the
    share of the class's pixels covered; nan for classes with < min_imgs qualifying images."""
    K, I = len(q), int(img.max()) + 1
    n = np.bincount(img * K + y, minlength=I * K).reshape(I, K)
    c = np.bincount(img * K + y, weights=(s <= q[y]).astype(float), minlength=I * K).reshape(I, K)
    ok = n >= min_px_img
    share = np.where(ok, c / np.maximum(n, 1), np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # classes in no image: nan, dropped by the caller
        cov = np.where(ok.sum(0) >= min_imgs, np.nanmean(share, 0), np.nan)
    cov[[c for c in EXCLUDE if c < K]] = np.nan
    return cov


def image_level_summary(y, s, img, q, alpha, min_px_img, min_imgs) -> dict:
    cov = per_image_class_coverage(y, s, img, q, min_px_img, min_imgs)
    ok = np.isfinite(cov)
    loss = 100 * (1 - alpha) - 100 * cov[ok]
    return dict(img_short=float(np.maximum(loss, 0).mean()) if ok.any() else np.nan, classes=int(ok.sum()),
                img_cov=float(100 * cov[ok].mean()) if ok.any() else np.nan)


def bootstrap_class_coverage(y, s, img, q, draws: int, rng: np.random.Generator):
    """Per-class coverage with an image-bootstrap 95% interval. Returns (n, cov, lo, hi)."""
    K, I = len(q), int(img.max()) + 1
    c = np.bincount(img * K + y, weights=(s <= q[y]).astype(float), minlength=I * K).reshape(I, K)
    n = np.bincount(img * K + y, minlength=I * K).reshape(I, K).astype(float)
    tot = n.sum(0)
    bw = np.stack([np.bincount(rng.integers(0, I, I), minlength=I) for _ in range(draws)])
    bc = (bw @ c) / np.maximum(bw @ n, 1)
    lo, hi = np.percentile(bc, [2.5, 97.5], axis=0)
    return tot, c.sum(0) / np.maximum(tot, 1), lo, hi
