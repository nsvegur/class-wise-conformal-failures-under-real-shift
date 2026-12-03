"""Image-level class-wise conformal risk control.

Unit: an image that holds >= min_px pixels of class k. Its loss at threshold lam is the share of its class-k pixels
whose score exceeds lam. Per class, lam is the smallest value with sum_i w_i L_i(lam) <= alpha (W + 1) - 1, i.e.
(weighted mean loss with one extra worst-case unit) <= alpha. Each image weighs 1; in the repair, prior images share
a total weight n0 per class.
"""
from __future__ import annotations

import numpy as np


def unit_weights(img, y, w_img, num_classes: int, min_px: int):
    """Per-pixel weight w_img[i] / n_ik for pixels of qualifying images (>= min_px pixels of their class), else 0.
    Also returns the (I, K) pixel counts."""
    K = num_classes
    I = int(img.max()) + 1 if len(img) else 0
    n = np.bincount(img * K + y, minlength=I * K).reshape(I, K) if I else np.zeros((0, K), int)
    nk = n[img, y] if I else np.zeros(0)
    return np.where(nk >= min_px, w_img[img] / np.maximum(nk, 1), 0.0), n


def _crc(s, y, a, Wk, alpha, K):
    q = np.full(K, np.inf)
    for k in range(K):
        m = (y == k) & (a > 0)
        if not m.any():
            continue
        c = alpha * (Wk[k] + 1) - 1
        if c < 0:
            continue
        o = np.argsort(-s[m])
        sd, ad = s[m][o], a[m][o]
        r = np.searchsorted(np.cumsum(ad), c, side="right")  # the top r pixels may be left out
        q[k] = sd[r] if r < len(sd) else -np.inf
    return q


def fit_crc(parts, num_classes: int, alpha: float, min_px: int = 5) -> np.ndarray:
    """parts: list of (s, y, img, weight per image). Thresholds from all parts together."""
    S, Y, A, Wk = [], [], [], np.zeros(num_classes)
    for s, y, img, wimg in parts:
        if len(s) == 0:
            continue
        a, n = unit_weights(img, y, wimg, num_classes, min_px)
        S.append(s); Y.append(y); A.append(a)
        Wk += ((n >= min_px) * wimg[:, None]).sum(0)
    if not S:
        return np.full(num_classes, np.inf)
    return _crc(np.concatenate(S), np.concatenate(Y), np.concatenate(A), Wk, alpha, num_classes)


class PriorCRC:
    """Prior images for the weighted image-level repair, sorted once per target."""

    def __init__(self, prior_parts, num_classes: int, min_px: int = 5):
        """prior_parts: list of (s, y, img) from the prior domains."""
        self.K, self.min_px = num_classes, min_px
        S, Y, A, tot = [], [], [], np.zeros(num_classes)
        for s, y, img in prior_parts:
            a, n = unit_weights(img, y, np.ones(int(img.max()) + 1), num_classes, min_px)
            S.append(s); Y.append(y); A.append(a); tot += (n >= min_px).sum(0)
        S, Y, A = np.concatenate(S), np.concatenate(Y), np.concatenate(A)
        self.tables, self.total = [], tot
        for k in range(num_classes):
            m = (Y == k) & (A > 0)
            o = np.argsort(S[m])
            sk, ak = S[m][o], A[m][o]
            self.tables.append((sk, np.r_[np.cumsum(ak[::-1])[::-1], 0.0]))  # suffix sums of unit weight

    def thresholds(self, s, y, img, n0: float, alpha: float) -> np.ndarray:
        """Prior images weigh n0 / (number of qualifying prior images) each; labelled images weigh 1 each."""
        K = self.K
        if len(img):
            a_l, n_l = unit_weights(img, y, np.ones(int(img.max()) + 1), K, self.min_px)
        else:
            a_l, n_l = np.zeros(0), np.zeros((0, K))
        q = np.full(K, np.inf)
        for k in range(K):
            sp, suf = self.tables[k]
            scale = n0 / self.total[k] if self.total[k] > 0 else 0.0
            m = (y == k) & (a_l > 0)
            o = np.argsort(s[m])
            st, at = s[m][o], a_l[m][o]
            suf_t = np.r_[np.cumsum(at[::-1])[::-1], 0.0]
            W = (n0 if self.total[k] > 0 else 0.0) + (n_l[:, k] >= self.min_px).sum()
            c = alpha * (W + 1) - 1
            if W == 0 or c < 0:
                continue
            excluded = lambda lam: (scale * suf[np.searchsorted(sp, lam, "right")]
                                    + suf_t[np.searchsorted(st, lam, "right")])
            cand = np.r_[sp, st]
            ok = excluded(cand) <= c + 1e-12
            if scale * suf[0] + suf_t[0] <= c + 1e-12:
                q[k] = -np.inf
            elif ok.any():
                q[k] = cand[ok].min()
        return q
