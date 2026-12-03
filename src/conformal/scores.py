"""Nonconformity scores. The paper uses LAC, s = 1 - p(true class); APS is a robustness check."""
import numpy as np


def lac(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 - probability of the true class."""
    return 1 - p[np.arange(len(y)), y]


def lac_all(p: np.ndarray) -> np.ndarray:
    """LAC score of every candidate class (n, K); class k is in the set when its score <= q_k."""
    return 1 - p


def aps_all(p: np.ndarray) -> np.ndarray:
    """APS score of every class: total probability of the classes ranked at or above it."""
    o = np.argsort(-p, 1)
    cs = np.cumsum(np.take_along_axis(p, o, 1), 1)
    out = np.empty_like(p)
    np.put_along_axis(out, o, cs, 1)
    return out


def randomised_aps_all(p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Randomised APS score of every class (n, K): probability mass ranked above the class plus u times its own,
    with u ~ U(0, 1) one draw per pixel (n, 1) (Romano et al., 2020)."""
    o = np.argsort(-p, 1)
    ps = np.take_along_axis(p, o, 1)
    above = np.empty_like(p)
    np.put_along_axis(above, o, np.cumsum(ps, 1) - ps, 1)
    return above + u * p


def class_rank(p: np.ndarray) -> np.ndarray:
    """Rank of every class by probability (1 = most probable), (n, K)."""
    K = p.shape[1]
    o = np.argsort(-p, 1)
    rank = np.empty_like(o)
    np.put_along_axis(rank, o, np.arange(1, K + 1)[None, :].repeat(len(p), 0), 1)
    return rank


def raps_all(p: np.ndarray, u: np.ndarray, lam: float = 0.01, k_reg: int = 2) -> np.ndarray:
    """RAPS score (Angelopoulos et al., 2021): randomised APS plus lam for every rank beyond k_reg."""
    return randomised_aps_all(p, u) + lam * np.maximum(0, class_rank(p) - k_reg)
