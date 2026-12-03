"""Whole-wrong-region error. A predicted segment (connected component of one predicted class) with >= min_seg labelled
pixels is wholly wrong when more than half of its labelled pixels are wrong. W = share of all wrong pixels that lie in
wholly wrong segments. Segment statistics come from the dense inference step (per image: n_lab, n_wrong, w_in).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def segments(pred: np.ndarray):
    """Connected components (4-connectivity) of each predicted class. Returns (segment map int32, class of each
    segment). Segments are numbered class by class, each in scipy's scan order, so the numbering is deterministic."""
    from scipy import ndimage
    seg = np.zeros(pred.shape, np.int32)
    cls, off = [], 0
    for k in np.unique(pred):
        lab, n = ndimage.label(pred == k)
        m = lab > 0
        seg[m] = lab[m] + off - 1
        cls += [int(k)] * n
        off += n
    return seg, np.array(cls, np.int64)


def image_region_stats(pred: np.ndarray, gt: np.ndarray, num_classes: int, min_seg: int = 100) -> dict:
    """One image: labelled and wrong pixel counts, and the wrong pixels inside wholly wrong segments (w_in; w_in400
    with segments of >= 400 labelled pixels). gt holds a value >= num_classes on unlabelled pixels."""
    seg, scls = segments(pred)
    v = gt < num_classes
    s, wrong = seg[v], (pred[v] != gt[v])
    n_lab = np.bincount(s, minlength=len(scls))
    n_wrong = np.bincount(s, weights=wrong, minlength=len(scls))
    whole = n_wrong > 0.5 * n_lab
    return dict(n_lab=int(v.sum()), n_wrong=int(wrong.sum()),
                w_in=int(n_wrong[(n_lab >= min_seg) & whole].sum()), w_in400=int(n_wrong[(n_lab >= 400) & whole].sum()))


def segment_flags(n_lab: np.ndarray, n_wrong: np.ndarray, min_seg: int = 100) -> np.ndarray:
    return (n_lab >= min_seg) & (n_wrong > 0.5 * n_lab)


def matched_w(t: pd.DataFrame, a: np.ndarray, b: np.ndarray, col="w_in", bin_width=0.05, min_img=10):
    """Matched W of image sets a and b (boolean masks on per-image rows t with err, n_wrong, col): per error-rate bin
    W_a and W_b, averaged with weight min(images in the bin) over bins with >= min_img images on both sides.
    Returns (W_a, W_b, bins used)."""
    t = t.assign(bin=np.minimum((t.err / bin_width).astype(int), int(round(1 / bin_width)) - 1))
    agg = lambda x: x.groupby("bin").agg(n=("img", "size"), w=(col, "sum"), e=("n_wrong", "sum"))
    j = agg(t[a]).join(agg(t[b]), lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.n_a >= min_img) & (j.n_b >= min_img) & (j.e_a > 0) & (j.e_b > 0)]
    if j.empty:
        return np.nan, np.nan, 0
    wt = np.minimum(j.n_a, j.n_b)
    return float(np.average(j.w_a / j.e_a, weights=wt)), float(np.average(j.w_b / j.e_b, weights=wt)), len(j)


def image_region_sizes(pred: np.ndarray, gt: np.ndarray, num_classes: int, sizes=(25, 50, 100, 400),
                       gt_min: int = 100) -> dict:
    """Sensitivity of W to the segment definition. w_in<s>: wrong pixels in wholly wrong predicted
    segments of >= s labelled pixels. w_gt: wrong pixels in ground-truth regions (connected components of one true
    class) of >= gt_min pixels of which more than half are wrong; it does not depend on how predictions fragment."""
    seg, scls = segments(pred)
    v = gt < num_classes
    s, wrong = seg[v], (pred[v] != gt[v])
    n_lab = np.bincount(s, minlength=len(scls))
    n_wrong = np.bincount(s, weights=wrong, minlength=len(scls))
    whole = n_wrong > 0.5 * n_lab
    out = dict(n_lab=int(v.sum()), n_wrong=int(wrong.sum()))
    for z in sizes:
        out[f"w_in{z}"] = int(n_wrong[(n_lab >= z) & whole].sum())
    gseg, gcls = segments(np.where(v, gt, num_classes))
    g = gseg[v]
    gn = np.bincount(g, minlength=len(gcls))
    gw = np.bincount(g, weights=wrong, minlength=len(gcls))
    out["w_gt"] = int(gw[(gn >= gt_min) & (gw > 0.5 * gn)].sum())
    return out
