"""Class-conditional (Mondrian) split conformal prediction, plain and weighted.

Weighted version (the repair): for class k, prior scores carry total weight n0 (each of the L_k prior pixels weighs
n0 / L_k) and each labelled target pixel weighs 1. With W = n0 + n_k, the threshold is the weighted quantile at level
min(1, (1 - alpha)(W + 1) / W).
"""
from __future__ import annotations

import numpy as np

from .marginal import conformal_quantile


def mondrian_thresholds(s: np.ndarray, y: np.ndarray, num_classes: int, alpha: float) -> np.ndarray:
    """Per-class conformal thresholds; +inf for classes with too few calibration pixels."""
    return np.array([conformal_quantile(s[y == k], alpha) for k in range(num_classes)])


def weighted_thresholds(s: np.ndarray, y: np.ndarray, prior_s: np.ndarray, prior_y: np.ndarray, n0: float,
                        num_classes: int, alpha: float) -> np.ndarray:
    """Reference implementation of the weighted per-class threshold (slow; used to test SortedPrior)."""
    q = np.full(num_classes, np.inf)
    for k in range(num_classes):
        t, ss = s[y == k], prior_s[prior_y == k]
        if len(ss) == 0 and len(t) == 0:
            continue
        vals = np.concatenate([ss, t])
        w = np.concatenate([np.full(len(ss), n0 / max(len(ss), 1)), np.ones(len(t))])
        o = np.argsort(vals, kind="stable")
        vals, w = vals[o], w[o]
        W = w.sum()
        level = min(1.0, (1 - alpha) * (W + 1) / W)
        if level >= 1:
            continue
        j = np.searchsorted(np.cumsum(w), level * W * (1 - 1e-12))  # same tie tolerance as SortedPrior
        q[k] = vals[min(j, len(vals) - 1)]
    return q


class SortedPrior:
    """Per-class prior scores, sorted once, for fast weighted thresholds across many label draws."""

    def __init__(self, s: np.ndarray, y: np.ndarray, num_classes: int):
        self.K = num_classes
        self.per_class = [np.sort(s[y == k]) for k in range(num_classes)]

    def counts(self) -> np.ndarray:
        return np.array([len(v) for v in self.per_class])

    def thresholds(self, s: np.ndarray, y: np.ndarray, n0: float, alpha: float) -> np.ndarray:
        """Weighted per-class thresholds; same result as weighted_thresholds without re-sorting the prior."""
        q = np.full(self.K, np.inf)
        for k in range(self.K):
            ss, t = self.per_class[k], np.sort(s[y == k])
            L, n = len(ss), len(t)
            if L == 0 and n == 0:
                continue
            wp = n0 / max(L, 1)
            W = wp * L + n
            level = min(1.0, (1 - alpha) * (W + 1) / W)
            if level >= 1:
                continue
            need = level * W * (1 - 1e-12)
            cand = []
            if n:  # cumulative weight at each target score
                ct = wp * np.searchsorted(ss, t, "right") + np.arange(1, n + 1)
                i = np.searchsorted(ct, need)
                if i < n:
                    cand.append(t[i])
            if L:  # cumulative weight at each prior score
                cs = wp * np.arange(1, L + 1) + np.searchsorted(t, ss, "right")
                j = np.searchsorted(cs, need)
                if j < L:
                    cand.append(ss[j])
            q[k] = min(cand) if cand else max(ss[-1] if L else -np.inf, t[-1] if n else -np.inf)
        return q
