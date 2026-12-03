"""Is the error increase under shift a change of class mix or a change of confusions?

With source confusion C_s(pred | true) and target class mix pi_t, the class-mix counterfactual keeps the source
confusions and swaps in the target mix: P_cf(true, pred) = pi_t(true) C_s(pred | true). Then

    err_t - err_s = (err_cf - err_s)  +  (err_t - err_cf)
                     class-mix part       confusion part

Under pure label shift (C_t = C_s) the confusion part is zero and class-wise coverage is preserved
(Proposition 1 in the paper).
"""
from __future__ import annotations

import numpy as np


def _diag(M):
    return np.diagonal(M, axis1=-2, axis2=-1)


def decompose(S: np.ndarray, T: np.ndarray, min_gap: float = 0.02) -> dict:
    """S, T: (..., K, K) source and target (true, pred) pixel counts. Returns error rates and the confusion share."""
    Ss = S + 1  # add-one smoothing of the source confusions
    Cs = Ss / Ss.sum(-1, keepdims=True)
    pit = T.sum(-1) / T.sum((-2, -1))[..., None]
    err_s = 1 - _diag(S).sum(-1) / S.sum((-2, -1))
    err_t = 1 - _diag(T).sum(-1) / T.sum((-2, -1))
    err_cf = 1 - _diag(pit[..., :, None] * Cs).sum(-1)
    gap = err_t - err_s
    share = np.where(np.abs(gap) >= min_gap, (err_t - err_cf) / np.where(gap == 0, 1, gap), np.nan)
    return dict(err_s=err_s, err_t=err_t, err_cf=err_cf, mix_part=err_cf - err_s, conf_part=err_t - err_cf,
                conf_share=share)


def bootstrap_decompose(src_counts: np.ndarray, tgt_counts: np.ndarray, draws: int, rng: np.random.Generator,
                        min_gap: float = 0.02):
    """Image bootstrap of the confusion share. src/tgt_counts: per-image (I, K, K). Returns the point estimate and a
    95% interval (nan when fewer than 90% of draws are defined)."""
    K = src_counts.shape[-1]
    s2, t2 = src_counts.reshape(len(src_counts), -1), tgt_counts.reshape(len(tgt_counts), -1)
    pt = decompose(src_counts.sum(0), tgt_counts.sum(0), min_gap)
    bs = np.stack([np.bincount(rng.integers(0, len(s2), len(s2)), minlength=len(s2)) for _ in range(draws)]) @ s2
    bt = np.stack([np.bincount(rng.integers(0, len(t2), len(t2)), minlength=len(t2)) for _ in range(draws)]) @ t2
    bb = decompose(bs.reshape(draws, K, K), bt.reshape(draws, K, K), min_gap)["conf_share"]
    lo, hi = np.nanpercentile(bb, [2.5, 97.5]) if np.isfinite(bb).mean() > 0.9 else (np.nan, np.nan)
    return pt, float(lo), float(hi)
