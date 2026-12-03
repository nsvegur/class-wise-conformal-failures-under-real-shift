"""Which confusions grow under shift: change of the row-normalised confusion matrix, target minus source."""
from __future__ import annotations

import numpy as np


def row_normalised(counts: np.ndarray) -> np.ndarray:
    """(K, K) (true, pred) counts -> P(pred | true)."""
    return counts / np.maximum(counts.sum(1, keepdims=True), 1)


def confusion_change(src_counts: np.ndarray, tgt_counts: np.ndarray, top: int = 5):
    """Off-diagonal change P_t(pred | true) - P_s(pred | true), and the share of all increase held by the top pairs."""
    K = src_counts.shape[0]
    d = (row_normalised(tgt_counts) - row_normalised(src_counts)) * ~np.eye(K, dtype=bool)
    inc = np.clip(d, 0, None)
    conc = np.sort(inc.ravel())[::-1][:top].sum() / max(inc.sum(), 1e-12)
    return d, float(conc)
