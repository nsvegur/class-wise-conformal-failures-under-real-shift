"""Split conformal prediction with one threshold for all classes."""
import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score; +inf when n is too small."""
    t = np.sort(np.asarray(scores))
    r = math.ceil((len(t) + 1) * (1 - alpha))
    return float(t[r - 1]) if 0 < r <= len(t) else np.inf


def marginal_thresholds(scores: np.ndarray, num_classes: int, alpha: float) -> np.ndarray:
    """The same marginal threshold repeated for every class (so it plugs into the class-wise evaluation)."""
    return np.full(num_classes, conformal_quantile(scores, alpha))
