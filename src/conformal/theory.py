"""Numerical checks of the paper's theory: the coverage bound and the label-budget impossibility.

Bound: with prior weight n0, n labelled target pixels of class k and threshold q, the target miss rate exceeds alpha
by at most lam * max(G(q) - F(q), 0), lam = n0 / (n0 + n + 1), where G and F are the prior and target score CDFs.

Impossibility: a class-wise image-level guarantee at level 1 - alpha that holds for every target distribution needs
at least ceil(1 / alpha) - 1 labelled images containing the class; with fewer the set must be the full label set.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import hypergeom


def bound_terms(prior_sorted: np.ndarray, target_sorted: np.ndarray, q: float, n0: float, n_lab: int):
    """Returns (lam, G(q) - F(q), predicted excess miss in points)."""
    G = np.searchsorted(prior_sorted, q, "right") / max(len(prior_sorted), 1)
    F = np.searchsorted(target_sorted, q, "right") / max(len(target_sorted), 1)
    lam = n0 / (n0 + n_lab + 1)
    return lam, G - F, 100 * lam * max(G - F, 0.0)


def min_labelled_images(alpha: float) -> int:
    return int(np.ceil(1 / alpha)) - 1


def p_budget_binds(I: int, I_k: int, m: int, alpha: float) -> float:
    """Probability that m images drawn at random from I (of which I_k contain class k) include fewer than the
    minimum number of images with class k."""
    return float(hypergeom(I, I_k, m).cdf(min_labelled_images(alpha) - 1))
