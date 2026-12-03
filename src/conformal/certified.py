"""Gap-adjusted image-level repair (named "certified" in the code): the one-sided bound of the paper's theorem turned
into a stricter calibration level.

Unit: an image with >= min_img_px pixels of class k; its loss at a threshold is the share of those pixels left out of
the set. Per class, every threshold is an index j into a grid of G candidate scores (G = include the class everywhere).

Per class and label draw:
  1. split the m labelled images into halves A and B;
  2. on A, estimate each prior domain's gap (target loss minus domain loss at a reference threshold), shrink it towards
     the across-class mean (empirical Bayes, strength kappa) and add z standard errors (an upper bound);
  3. choose domain weights and a stricter level a = alpha - sum_d w_d u_d / (W + n + 1) so the bound stays <= alpha;
  4. calibrate on B with conformal risk control at level a;
  5. swap the halves and keep the larger threshold.
"""
from __future__ import annotations

import numpy as np

WEIGHT_TOTALS = [5, 10, 20, 40, 80]
SCHEMES = ["pooled", "uniform", "invcost", "harder"]


def image_curves(s, y, img, k, grid, min_img_px=5):
    """Per qualifying image: loss curve L_i[j] = share of its class-k pixels with score > grid[j]. Returns (curves
    (n_img, G), image ids)."""
    m = y == k
    if not m.any():
        return np.zeros((0, len(grid))), np.zeros(0, np.int64)
    im, b = img[m], np.searchsorted(grid, s[m], "left")
    ids, inv, n = np.unique(im, return_inverse=True, return_counts=True)
    H = np.zeros((len(ids), len(grid) + 1))
    np.add.at(H, (inv, b), 1.0)
    C = np.cumsum(H[:, ::-1], 1)[:, ::-1][:, 1:] / n[:, None]
    ok = n >= min_img_px
    return C[ok], ids[ok]


def crc_index(prior, w, cal, a, G):
    """Smallest grid index j with (sum_d w_d R_d[j] + sum_i L_i[j] + 1) / (W + n + 1) <= a; prior (D, G), cal (n, G).
    Returns G (include the class everywhere) when no index qualifies."""
    Wt = w.sum() + len(cal)
    if a <= 0:
        return G
    L = w @ prior + cal.sum(0)
    ok = np.flatnonzero((L + 1) / (Wt + 1) <= a)
    return int(ok[0]) if len(ok) else G


def gap_stats(prior, nd, fit, alpha, G, ref_weight=20):
    """Per class: each domain's gap R_fit - R_d at the reference threshold (pooled prior weight ref_weight fitted on
    `fit`), its per-image spread, and the number of fit images. prior/nd/fit: lists over classes."""
    K, D = len(prior), len(prior[0])
    g, sd, n = np.full((K, D), np.nan), np.full((K, D), np.nan), np.zeros(K)
    for k in range(K):
        F = fit[k]; n[k] = len(F)
        if len(F) == 0 or nd[k].sum() == 0:
            continue
        j = min(crc_index(prior[k], ref_weight * nd[k] / nd[k].sum(), F, alpha, G), G - 1)
        g[k] = F[:, j].mean() - prior[k][:, j]
        sd[k] = F[:, j].std(ddof=1) if len(F) > 1 else np.nan
    return g, sd, n


def gap_bounds(g, sd, n, upper: bool, kappa=5.0, z=1.2816):
    """Empirical-Bayes shrinkage across classes, u_dk = (n_k g_dk + kappa gbar_d) / (n_k + kappa), plus
    z sd / sqrt(n_k + kappa) when upper (sd pooled over classes where missing)."""
    ok = np.isfinite(g[:, 0]) & (n > 0)
    if not ok.any():
        return np.ones_like(g)
    gbar = (n[ok, None] * g[ok]).sum(0) / n[ok].sum()
    sdp = np.nanmedian(sd[ok], 0) if np.isfinite(sd[ok]).any() else np.full(g.shape[1], 0.2)
    gk = np.where(ok[:, None], g, 0.0); nk = np.where(ok, n, 0)[:, None]
    u = (nk * gk + kappa * gbar) / (nk + kappa)
    if upper:
        u = u + z * np.where(np.isfinite(sd), sd, sdp) / np.sqrt(nk + kappa)
    return u


def weightings(u, nd):
    """Candidate domain weightings: target only, then for each total weight W the schemes pooled (by image count),
    uniform, inverse gap bound, and only domains no harder than the target."""
    out = [("tgt", 0, np.zeros(len(u)))]
    ok = nd > 0
    if not ok.any():
        return out
    up = np.maximum(u, 0)
    for W in WEIGHT_TOTALS:
        for sch in SCHEMES:
            if sch == "pooled":
                w = nd / nd.sum()
            elif sch == "uniform":
                w = ok / ok.sum()
            elif sch == "invcost":
                w = ok / (up + 0.01); w /= w.sum()
            else:
                h = (u <= 0) & ok
                if not h.any():
                    continue
                w = h / h.sum()
            out.append((sch, W, W * w))
    return out


def choose(prior, nd, u, fit, cal, alpha, G):
    """Pick the weighting with the smallest threshold on `fit` at the level that keeps the bound <= alpha; return its
    threshold index on `cal` and its name."""
    best = None
    for sch, W, w in weightings(u, nd):
        a = alpha - (w * np.maximum(u, 0)).sum() / (W + len(cal) + 1)
        j_sel = crc_index(prior, w, fit, a, G)
        if best is None or j_sel < best[0]:
            best = (j_sel, w, a, sch, W)
    _, w, a, sch, W = best
    return crc_index(prior, w, cal, a, G), f"{sch}_{W}"
