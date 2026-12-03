"""Matched comparison of a natural condition against pooled synthetic shift.

Images are grouped by per-image error rate (bins of width `bin_width`); each matched draw takes the same number of
distinct images per bin from both sides. Optionally both sides are reweighted to their common predicted-class mix.
"""
from __future__ import annotations

import numpy as np

from ..data.pixels import Pixels


class ImagePool:
    """Pixels of one or more conditions grouped by image, for image-level resampling."""

    def __init__(self, x: Pixels):
        o = np.argsort(x.img, kind="stable")
        self.gt, self.pred, self.s, self.img = x.gt[o], x.pred[o], x.s[o], x.img[o]
        _, self.img = np.unique(self.img, return_inverse=True)
        self.start = np.searchsorted(self.img, np.arange(self.img.max() + 2))
        err = (self.gt != self.pred).astype(float)
        self.err = err
        self.rate = np.add.reduceat(err, self.start[:-1]) / np.diff(self.start)

    @property
    def n_images(self) -> int:
        return len(self.rate)

    def pixel_index(self, ids) -> np.ndarray:
        return np.concatenate([np.arange(self.start[i], self.start[i + 1]) for i in ids])


def matched_ids(rate_a: np.ndarray, rate_b: np.ndarray, rng: np.random.Generator, bin_width: float = 0.05):
    """Equal numbers of distinct images per error-rate bin from both sides.
    Returns (ids_a, ids_b, share of side-a images kept)."""
    top = int(round(1 / bin_width))
    ba = np.minimum((rate_a / bin_width).astype(int), top)
    bb = np.minimum((rate_b / bin_width).astype(int), top)
    ia, ib = [], []
    for b in np.unique(ba):
        ca, cb = np.flatnonzero(ba == b), np.flatnonzero(bb == b)
        k = min(len(ca), len(cb))
        if k:
            ia.append(rng.choice(ca, k, replace=False))
            ib.append(rng.choice(cb, k, replace=False))
    if not ia:
        return np.array([], int), np.array([], int), 0.0
    ia, ib = np.concatenate(ia), np.concatenate(ib)
    return ia, ib, len(ia) / len(ba)


def eta2(pred: np.ndarray, err: np.ndarray, K: int, w: np.ndarray | None = None) -> float:
    """Between-class share of the variance of the per-pixel error indicator, classes = predicted class."""
    w = np.ones(len(err)) if w is None else w
    W = w.sum()
    if W == 0:
        return np.nan
    mu = (w * err).sum() / W
    v = (w * (err - mu) ** 2).sum() / W
    if v == 0:
        return np.nan
    n = np.bincount(pred, weights=w, minlength=K)
    m = np.bincount(pred, weights=w * err, minlength=K) / np.maximum(n, 1e-12)
    return float((n * (m - mu) ** 2).sum() / W / v)


def common_class_weights(pred_a, pred_b, K):
    """Per-pixel weights giving both sides the average of their predicted-class mixes."""
    pa = np.bincount(pred_a, minlength=K) / len(pred_a)
    pb = np.bincount(pred_b, minlength=K) / len(pred_b)
    pc = (pa + pb) / 2
    return (pc / np.maximum(pa, 1e-12))[pred_a], (pc / np.maximum(pb, 1e-12))[pred_b]
