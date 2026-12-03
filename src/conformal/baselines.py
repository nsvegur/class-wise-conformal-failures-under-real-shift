"""Baselines compared against the repair (all return per-class thresholds on the LAC score unless noted)."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln
from scipy.stats import binom
from sklearn.cluster import KMeans

from .class_conditional import mondrian_thresholds
from .marginal import conformal_quantile


# ---------------------------------------------------------------- target-only and Han et al.
def target_only(s_lab, y_lab, fallback, K, alpha):
    """Per-class conformal on the labelled target pixels; classes with too few pixels fall back (e.g. to the source)."""
    q = mondrian_thresholds(s_lab, y_lab, K, alpha)
    return np.where(np.isfinite(q), q, fallback)


def han_pac(s_lab, y_lab, K, alpha, delta=0.05):
    """Han et al. (2026), Algorithm 1 per class with pixels as units: the k_c-th order statistic of the labelled
    scores with k_c = min{k : P[Bin(m_c, 1 - alpha) >= k] <= delta / (2K)}; +inf (full set) if no such k."""
    dc = delta / (2 * K)
    q = np.full(K, np.inf)
    for k in range(K):
        t = np.sort(s_lab[y_lab == k])
        n = len(t)
        if n == 0 or (1 - alpha) ** n > dc:
            continue
        ks = np.arange(1, n + 1)
        ok = binom.sf(ks - 1, n, 1 - alpha) <= dc
        if ok.any():
            q[k] = t[ks[ok][0] - 1]
    return q


def han_min_images(K, alpha, delta=0.05) -> int:
    """Labelled units per class below which Han et al.'s threshold is the full set."""
    return math.ceil(math.log(delta / (2 * K)) / math.log(1 - alpha))


# ---------------------------------------------------------------- temperature scaling
TGRID = np.exp(np.linspace(np.log(0.25), np.log(8), 61))


def softmax_T(logp, T):
    z = logp / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logp, y):
    """Single temperature by grid search on the negative log-likelihood."""
    best, bt = np.inf, 1.0
    for T in TGRID:
        z = logp / T
        mx = z.max(1)
        nll = -(z[np.arange(len(y)), y] - np.log(np.exp(z - mx[:, None]).sum(1)) - mx).mean()
        if nll < best:
            best, bt = nll, T
    return bt


def fit_class_temperature(logp, y, K, lam=0.01):
    """One temperature per class (L-BFGS on NLL with a small ridge on log T)."""
    n = len(y)

    def f(u):
        T = np.exp(u)
        z = logp / T[None, :]
        mx = z.max(1, keepdims=True)
        e = np.exp(z - mx)
        Z = e.sum(1)
        nll = -(z[np.arange(n), y] - mx[:, 0] - np.log(Z)).mean()
        g = e / Z[:, None]
        g[np.arange(n), y] -= 1
        return nll + lam * (u ** 2).sum(), (g * -z).mean(0) + 2 * lam * u

    r = minimize(f, np.zeros(K), jac=True, method="L-BFGS-B", bounds=[(np.log(0.1), np.log(10))] * K)
    return np.exp(r.x)


# ---------------------------------------------------------------- multi-environment baselines
def per_environment_thresholds(envs, K, alpha):
    """(M, K) class-wise thresholds per environment; envs: list of (s, y)."""
    return np.stack([mondrian_thresholds(s, y, K, alpha) for s, y in envs])


def union(envs, K, alpha):
    """The largest per-environment threshold per class (covers every environment seen)."""
    Sq = per_environment_thresholds(envs, K, alpha)
    return np.where(np.isfinite(Sq), Sq, -np.inf).max(0)


def _qplus(v, d):
    v = np.sort(v[np.isfinite(v)]) if np.isfinite(v).any() else np.array([np.inf])
    r = math.ceil((1 - d) * (len(v) + 1))
    return v[r - 1] if r <= len(v) else np.inf


def multi_environment(envs, K, alpha, delta=0.2):
    """Per class, the (1 - delta) conformal quantile over the per-environment thresholds."""
    Sq = per_environment_thresholds(envs, K, alpha)
    return np.array([_qplus(Sq[:, k], delta) for k in range(K)])


def class_clusters(s_src, y_src, K, n_clusters=5, levels=(0.5, 0.6, 0.7, 0.8, 0.9), seed=0):
    """Clustered conformal (Ding et al. 2023): group classes by the quantiles of their source scores."""
    emb = np.stack([np.quantile(s_src[y_src == k], levels) if (y_src == k).sum() >= 20 else np.ones(len(levels))
                    for k in range(K)])
    return KMeans(n_clusters, n_init=10, random_state=seed).fit_predict(emb)


def clustered(s_lab, y_lab, clusters, fallback, alpha):
    q = fallback.copy()
    for c in np.unique(clusters):
        members = np.flatnonzero(clusters == c)
        t = conformal_quantile(s_lab[np.isin(y_lab, members)], alpha)
        if np.isfinite(t):
            q[members] = t
    return q


# ---------------------------------------------------------------- synthetic-powered inference (Bashari et al.)
def spi_class(real, syn, alpha, beta=0.4, with_band=False):
    """Synthetic-powered conformal for one class (Bashari et al., 2026). real, syn: sorted scores. Returns a function
    score -> included; with_band also the (lower, upper) worst-case coverage band of the construction."""
    n, N = len(real), len(syn)
    r = np.arange(1, n + 2)[:, None].astype(float)
    k = np.arange(N + 1)[None, :].astype(float)
    lp = (gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1) + betaln(k + r, N - k + n + 2 - r)
          - betaln(r, n + 2 - r))
    cdf = np.cumsum(np.exp(lp), 1)
    ppf = lambda q: (cdf < q - 1e-12).sum(1)
    Rm = np.minimum(ppf(beta / 2) + 1, N + 1)
    Rp = np.minimum(ppf(1 - beta / 2) + 1, N + 1)
    S = np.r_[syn, np.inf]
    Lw, Uw = S[np.maximum(Rm, 1) - 1], S[Rp - 1]
    qi = int(np.ceil((1 - alpha) * (N + 1)))
    Q = S[qi - 1] if qi <= N else np.inf

    def included(eta):
        ri = np.searchsorted(real, eta, "left")
        lo, up = Lw[ri], Uw[ri]
        c = np.searchsorted(syn, eta, "right")
        nn = np.where(c > 0, S[np.maximum(c, 1) - 1], -np.inf)
        T = np.where(eta >= up, up, np.where(eta < lo, lo, nn))
        return T <= Q

    if with_band:
        return included, (float((Rp <= qi).mean()), float((Rm <= qi).mean()))
    return included


def resized(s_lab, y_lab, envs, K, alpha, rng, delta=0.2, alpha0=0.05, eps=1e-3, min_lab=20):
    """Multi-environment resizing (Duchi et al. 2025): per class, scale a high quantile of the labelled target scores
    by the (1 - delta) conformal quantile, over environments, of the ratio between each environment's class-wise
    threshold and its own high quantile on a subsample of the same size. Classes with fewer than `min_lab` labelled
    pixels keep the first environment's threshold (the clean source)."""
    Sq = per_environment_thresholds(envs, K, alpha)
    q = Sq[0].copy()
    for k in range(K):
        tk = s_lab[y_lab == k]
        if len(tk) < min_lab:
            continue
        st = np.quantile(tk, 1 - alpha0) + eps
        ratios = []
        for i, (s, y) in enumerate(envs):
            ek = s[y == k]
            if len(ek) < len(tk) or not np.isfinite(Sq[i, k]):
                continue
            si = np.quantile(rng.choice(ek, len(tk), replace=False), 1 - alpha0) + eps
            ratios.append(Sq[i, k] / si)
        if ratios:
            q[k] = min(1.0, _qplus(np.array(ratios), delta) * st)
    return q

