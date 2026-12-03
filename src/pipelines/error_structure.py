"""Appendix "The cause: further results": how class-level the errors are, where the class mix matters, why a clean
error model does not transfer, and how much error different models share.

  scene_eta2         eta^2 (share of the error variance explained by the predicted class) per condition, for the
                     scene x corruption design (Cityscapes / IDD x clean / corrupted) and Foggy Cityscapes
  error_model_transfer  an error model fitted on clean pixels (error rate per predicted class, optionally per softmax
                     bin) and recalibrated to the target's error rate: share of the explainable error variance it
                     recovers, natural against matched synthetic shift
  crossfit_transfer  the same with the explainable variance cross-fitted over images (5 folds)
  class_mix_oracle   the clean per-class error profile against the profile corrected to the target's true class mix
                     (Bayes rule with the clean confusion matrix): recovered share at matched error rate
  error_overlap      for every pair of models, the share of their error mass on pixels both get wrong

These analyses read the stored pixel files directly (valid = label and prediction among the 19 classes). Each model
has one random generator, seeded by its run name, so reruns give the same numbers.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd

from ..analysis.matching import matched_ids
from ..data.pixels import K, _stem
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name

NB, MIN_CELL, FOLDS = 10, 30, 5


def _npz(run_dir, cond, probs=False):
    p = f"{run_dir}/{_stem(cond)}{'_probs' if probs else ''}.npz"
    return np.load(p) if os.path.exists(p) else None


def _eta2(g, e, w=None, k=None):
    """Weighted eta^2 of e on the groups g (k groups; default: as many as g needs)."""
    w = np.ones(len(e)) if w is None else w
    W = w.sum()
    if W == 0:
        return np.nan
    mu = (w * e).sum() / W
    v = (w * (e - mu) ** 2).sum() / W
    if v == 0:
        return np.nan
    n = np.bincount(g, weights=w, minlength=k or 0)
    m = np.bincount(g, weights=w * e, minlength=k or 0) / np.maximum(n, 1e-12)
    return float((n * (m - mu) ** 2).sum() / W / v)


def _common_weights(pa_, pb_):
    pa, pb = np.bincount(pa_, minlength=K) / len(pa_), np.bincount(pb_, minlength=K) / len(pb_)
    pc = (pa + pb) / 2
    return (pc / np.maximum(pa, 1e-12))[pa_], (pc / np.maximum(pb, 1e-12))[pb_]


# ------------------------------------------------------------------------------------------- scene x corruption
def scene_eta2(run_dir) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    cells = {"cityscapes": [C["no_shift_control"]], "cityscapes_c": C["synthetic"] + C["noise"], "idd": ["idd_val"],
             "idd_c": C.get("idd_c", []), "foggy": C.get("foggy", [])}
    rows = []
    for cell, conds in cells.items():
        for cond in conds:
            z = _npz(run_dir, cond)
            if z is None:
                continue
            m = (z["gt"].astype(int) < K) & (z["pred"].astype(int) < K)
            if cell == "idd":
                m &= z["img"] < C.get("idd_c_images", 150)  # the images that IDD-C corrupts
            pred, e = z["pred"][m].astype(int), z["err"][m].astype(float)
            rows.append(dict(run=run, cell=cell, cond=cond, noise=cond in C["noise"] or cond.endswith(("gaussian_noise", "shot_noise")),
                             err=e.mean(), eta2=_eta2(pred, e, k=K)))
    return rows


# ------------------------------------------------------------------------------------------- clean error model
def _usable(x):
    return x is not None and np.isfinite(x).all() and np.nanstd(x) > 0


class _BinPool:
    """Pixels grouped by image: predicted class, error, signal bins (one column per signal)."""

    def __init__(self, parts):
        self.pred, self.err, self.img, self.bins = [np.concatenate(x) for x in zip(*parts)]
        _, self.img = np.unique(self.img, return_inverse=True)
        o = np.argsort(self.img, kind="stable")
        self.pred, self.err, self.img, self.bins = self.pred[o], self.err[o], self.img[o], self.bins[o]
        self.start = np.searchsorted(self.img, np.arange(self.img.max() + 2))
        self.rate = np.array([self.err[a:b].mean() for a, b in zip(self.start[:-1], self.start[1:])])

    def take(self, ids):
        idx = np.concatenate([np.arange(self.start[i], self.start[i + 1]) for i in ids])
        return self.pred[idx], self.err[idx], self.bins[idx]


def _load_binned(run_dir, cond, sigs, edges):
    z = _npz(run_dir, cond)
    if z is None:
        return None
    gt, pred, img = z["gt"].astype(int), z["pred"].astype(int), z["img"].astype(int)
    v = (gt < K) & (pred < K)
    B = np.full((v.sum(), len(sigs)), -1, int)  # -1: signal missing for this condition
    for j, s in enumerate(sigs):
        if s == "none":
            B[:, j] = 0
        elif s in z.files and _usable(z[s][v]) and s in edges:
            B[:, j] = np.searchsorted(edges[s], z[s][v])
    return pred[v], (pred[v] != gt[v]).astype(float), img[v], B


class ErrorModel:
    """E[error | predicted class, signal bin] fitted on clean pixels; sparse cells fall back to the class, then global."""

    def __init__(self, pred, err, b):
        c = pred * (NB + 1) + 1 + b
        n = np.bincount(c, minlength=K * (NB + 1))
        s = np.bincount(c, weights=err, minlength=K * (NB + 1))
        nk, sk = np.bincount(pred, minlength=K), np.bincount(pred, weights=err, minlength=K)
        cls = np.where(nk >= MIN_CELL, sk / np.maximum(nk, 1), err.mean())
        self.fine_ok = n >= MIN_CELL
        self.table = np.where(self.fine_ok, s / np.maximum(n, 1), np.repeat(cls, NB + 1))

    def cells(self, pred, b):
        c = pred * (NB + 1) + 1 + b
        return np.where(self.fine_ok[c], c, pred * (NB + 1))


def _logit_shift_r2(table, nw, ew, err, w, mu, var):
    """R^2 of the table after a scalar logit shift that makes its weighted mean equal the target error rate."""
    W = w.sum()
    g = np.clip(table, 1e-4, 1 - 1e-4)
    sse = lambda q: ((w * err * err).sum() - 2 * (q * ew).sum() + (q * q * nw).sum()) / W
    raw = 1 - sse(g) / var
    lg, lo, hi = np.log(g / (1 - g)), -12.0, 12.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if (nw / (1 + np.exp(-(lg + mid)))).sum() / W < mu:
            lo = mid
        else:
            hi = mid
    return raw, 1 - sse(1 / (1 + np.exp(-(lg + (lo + hi) / 2)))) / var


def model_scores(model: ErrorModel, pred, err, b, w):
    """(explainable share in-sample, raw R^2, recalibrated R^2, recovered share = recalibrated / explainable)."""
    W = w.sum()
    mu = (w * err).sum() / W
    var = (w * (err - mu) ** 2).sum() / W
    if var == 0:
        return None
    cell = model.cells(pred, b)
    oracle = _eta2(cell, err, w)
    nw = np.bincount(cell, weights=w, minlength=len(model.table))
    ew = np.bincount(cell, weights=w * err, minlength=len(model.table))
    raw, cor = _logit_shift_r2(model.table, nw, ew, err, w, mu, var)
    return oracle, raw, cor, cor / oracle if oracle > 0 else np.nan


def _synthetic_pool(run_dir, conds, loader):
    parts, off = [], 0
    for c in conds:
        x = loader(run_dir, c)
        if x is not None:
            parts.append((x[0], x[1], x[2] + off, *x[3:]))
            off += x[2].max() + 1
    return parts


def error_model_transfer(run_dir, draws: int = 200, signals=("none", "msp")) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run)
    clean = _npz(run_dir, C["source"])
    edges = {s: np.quantile(clean[s], np.linspace(0, 1, NB + 1)[1:-1])
             for s in signals if s != "none" and s in clean.files and _usable(clean[s])}
    sigs = [s for s in signals if s == "none" or s in edges]
    cp, ce, _, cb = _load_binned(run_dir, C["source"], sigs, edges)
    models = {s: ErrorModel(cp, ce, cb[:, j]) for j, s in enumerate(sigs)}
    rows = []
    ref = _load_binned(run_dir, C["no_shift_control"], sigs, edges)
    if ref is not None:
        for j, s in enumerate(sigs):
            o, r, c, rec = model_scores(models[s], ref[0], ref[1], ref[3][:, j], np.ones(len(ref[1])))
            rows.append(dict(run=run, cond=C["no_shift_control"], signal=s, side="ref", oracle=o, raw=r, cor=c, rec=rec))
    syn = _BinPool(_synthetic_pool(run_dir, C["synthetic"], lambda d, c: _load_binned(d, c, sigs, edges)))
    for cond in C["natural"]:
        x = _load_binned(run_dir, cond, sigs, edges)
        if x is None:
            continue
        nat = _BinPool([x])
        acc = {s: [] for s in sigs}
        for _ in range(draws):
            ni, si, _ = matched_ids(nat.rate, syn.rate, rng)
            if len(ni) < 10:
                continue
            pn, en, bn = nat.take(ni)
            ps, es, bs = syn.take(si)
            wn, ws = _common_weights(pn, ps)
            for j, s in enumerate(sigs):
                if (bn[:, j] < 0).any() or (bs[:, j] < 0).any():
                    continue
                a, b = model_scores(models[s], pn, en, bn[:, j], wn), model_scores(models[s], ps, es, bs[:, j], ws)
                if a and b:
                    acc[s].append(a + b)
        for s, v in acc.items():
            if not v:
                continue
            v = np.array(v)
            d = v[:, 3] - v[:, 7]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            m = np.nanmean(v, 0)
            rows.append(dict(run=run, cond=cond, signal=s, side="pair", oracle_nat=m[0], raw_nat=m[1], cor_nat=m[2],
                             rec_nat=m[3], oracle_syn=m[4], raw_syn=m[5], cor_syn=m[6], rec_syn=m[7],
                             rec_diff=np.nanmean(d), diff_lo=lo, diff_hi=hi, draws=len(v)))
    return rows


# ------------------------------------------------------------------------------------------- cross-fitted
class _MspPool:
    def __init__(self, parts):
        self.gt, self.pred, self.img, self.msp = [np.concatenate(x) for x in zip(*parts)]
        _, self.img = np.unique(self.img, return_inverse=True)
        o = np.argsort(self.img, kind="stable")
        for a in ("gt", "pred", "img", "msp"):
            setattr(self, a, getattr(self, a)[o])
        self.err = (self.gt != self.pred).astype(float)
        self.start = np.searchsorted(self.img, np.arange(self.img.max() + 2))
        self.rate = np.array([self.err[a:b].mean() for a, b in zip(self.start[:-1], self.start[1:])])

    def idx(self, ids):
        return np.concatenate([np.arange(self.start[i], self.start[i + 1]) for i in ids])


def _load_msp(run_dir, cond):
    z = _npz(run_dir, cond)
    if z is None:
        return None
    gt, pred, img, msp = z["gt"].astype(int), z["pred"].astype(int), z["img"].astype(int), z["msp"].astype(float)
    v = (gt < K) & (pred < K) & np.isfinite(msp)
    return gt[v], pred[v], img[v], msp[v]


def _cv_r2(cell, err, w, img, rng, f=FOLDS):
    """Explainable share with the cell means fitted on the other image folds."""
    u = np.unique(img)
    fo = (rng.permutation(len(u)) % f)[np.searchsorted(u, img)]
    W = w.sum(); mu = (w * err).sum() / W; var = (w * (err - mu) ** 2).sum() / W
    n = cell.max() + 1; g = np.zeros(len(err))
    for k in range(f):
        tr, te = fo != k, fo == k
        nn = np.bincount(cell[tr], weights=w[tr], minlength=n); ss = np.bincount(cell[tr], weights=w[tr] * err[tr], minlength=n)
        m0 = ss.sum() / nn.sum()
        g[te] = np.where(nn > 0, ss / np.maximum(nn, 1e-12), m0)[cell[te]]
    return 1 - (w * (err - g) ** 2).sum() / W / var


def crossfit_transfer(run_dir, draws: int = 30) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run)
    cl = _load_msp(run_dir, C["source"])
    edges = np.quantile(cl[3], np.linspace(0, 1, NB + 1)[1:-1])
    b = lambda m: np.searchsorted(edges, m).clip(0, NB - 1)
    M = {"none": ErrorModel(cl[1], cl[1] != cl[0], np.zeros(len(cl[0]), int)), "msp": ErrorModel(cl[1], cl[1] != cl[0], b(cl[3]))}
    syn = _MspPool(_synthetic_pool(run_dir, C["synthetic"], _load_msp))
    rows = []

    def score(s, P, i, w):
        bb = np.zeros(len(i), int) if s == "none" else b(P.msp[i])
        cell = M[s].cells(P.pred[i], bb)
        o, _, cr, rec = model_scores(M[s], P.pred[i], P.err[i], bb, w)
        cv = _cv_r2(cell, P.err[i], w, P.img[i], rng)
        return dict(r_in=o, r_cv=cv, cor=cr, rec=rec, rec_cv=cr / cv if cv > 0 else np.nan)

    refp = _load_msp(run_dir, C["no_shift_control"])
    if refp is not None:
        rp = _MspPool([refp])
        for s in M:
            r = score(s, rp, np.arange(len(rp.err)), np.ones(len(rp.err)))
            rows.append(dict(run=run, cond=C["no_shift_control"], side="ref", signal=s, **r))
    for cond in C["natural"]:
        x = _load_msp(run_dir, cond)
        if x is None:
            continue
        nat, A = _MspPool([x]), []
        for _ in range(draws):
            ni, si, _ = matched_ids(nat.rate, syn.rate, rng)
            if len(ni) < 10:
                continue
            a, c = nat.idx(ni), syn.idx(si)
            wn, ws = _common_weights(nat.pred[a], syn.pred[c])
            d = {}
            for s in M:
                for side, P_, i, w in (("nat", nat, a, wn), ("syn", syn, c, ws)):
                    d.update({f"{s}_{side}_{k}": v for k, v in score(s, P_, i, w).items()})
            A.append(d)
        if A:
            rows.append(dict(run=run, cond=cond, side="pair", draws=len(A), **pd.DataFrame(A).mean().to_dict()))
    return rows


# ------------------------------------------------------------------------------------------- class mix oracle
class _Target:
    """Images reduced to per-image (predicted class) pixel and error counts and full-resolution confusion counts."""

    def __init__(self, parts):
        self.n = np.concatenate([p["n"] for p in parts]); self.e = np.concatenate([p["e"] for p in parts])
        self.cnt = np.concatenate([p["cnt"] for p in parts])
        self.I = len(self.n)
        self.rate = self.e.sum(1) / self.n.sum(1)


def _load_counts(run_dir, cond):
    z, p = _npz(run_dir, cond), _npz(run_dir, cond, probs=True)
    if z is None or p is None:
        return None
    gt, pred, img = z["gt"].astype(np.int64), z["pred"].astype(np.int64), z["img"].astype(np.int64)
    lg = p["logits"].astype(np.float32)
    v = (gt < K) & (pred < K) & p["scored"] & np.isfinite(lg).all(1)
    gt, pred, img = gt[v], pred[v], img[v]
    cnt = p["counts"].astype(np.int64)
    keep = np.flatnonzero(np.bincount(img, minlength=len(cnt)) > 0)
    remap = -np.ones(len(cnt), np.int64); remap[keep] = np.arange(len(keep))
    img, I = remap[img], len(keep)
    n = np.bincount(img * K + pred, minlength=I * K).reshape(I, K).astype(float)
    e = np.bincount(img * K + pred, weights=(gt != pred).astype(float), minlength=I * K).reshape(I, K)
    return dict(n=n, e=e, cnt=cnt[keep].astype(float))


def _pool_counts(run_dir, conds):
    parts = [x for x in (_load_counts(run_dir, c) for c in conds) if x is not None]
    return _Target(parts) if parts else None


def _prior_corrected(pi, Cs):
    """Per predicted class error rate under true class mix pi, with the clean confusion Cs[j, k] = P(pred k | true j)."""
    return 1 - pi * np.diag(Cs) / (pi @ Cs)


def _class_weights(tn, ts, bn, bs):
    pa, pb = bn @ tn.n, bs @ ts.n
    pa, pb = pa / pa.sum(), pb / pb.sum()
    pc = (pa + pb) / 2
    return pc / np.maximum(pa, 1e-12), pc / np.maximum(pb, 1e-12)


def _side(t, bw, w, folds, tables):
    """Recalibrated R^2 of each table row; in-sample and cross-fitted explainable share; true class mix."""
    N, E = bw @ t.n, bw @ t.e
    nw, ew = w * N, w * E
    W = nw.sum(); mu = ew.sum() / W; var = mu - mu * mu
    g = np.clip(tables, 1e-4, 1 - 1e-4); lg = np.log(g / (1 - g))
    lo, hi = np.full(len(g), -12.0), np.full(len(g), 12.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        below = (nw / (1 + np.exp(-(lg + mid[:, None])))).sum(1) / W < mu
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    q = 1 / (1 + np.exp(-(lg + ((lo + hi) / 2)[:, None])))
    cor = 1 - (ew.sum() - 2 * (q * ew).sum(1) + (q * q * nw).sum(1)) / W / var
    ok = N > 0
    ora_in = 1 - (ew.sum() - (w[ok] * E[ok] ** 2 / N[ok]).sum()) / W / var
    sse = 0.0
    for f in range(FOLDS):
        tr, te = bw * (folds != f), bw * (folds == f)
        Nt, Et = tr @ t.n, tr @ t.e
        m0 = (w * Et).sum() / max((w * Nt).sum(), 1e-12)
        tab = np.where(Nt > 0, Et / np.maximum(Nt, 1e-12), m0)
        Nv, Ev = te @ t.n, te @ t.e
        sse += (w * (Ev - 2 * tab * Ev + tab * tab * Nv)).sum()
    M_ = np.tensordot(bw, t.cnt, 1) * w[None, :]
    return cor, ora_in, 1 - sse / W / var, M_.sum(1) / M_.sum()


def _evaluate(t, bw, w, folds, Cs, es):
    pi = _side(t, bw, w, folds, es[None])[3]
    cor, oi, oc, _ = _side(t, bw, w, folds, np.vstack([es, _prior_corrected(pi, Cs)]))
    return cor / oc, cor / oi


def class_mix_oracle(run_dir, draws: int = 200, n_perm: int = 100, n_boot: int = 1000) -> list[dict]:
    """Recovered share of the clean profile (src) and the profile corrected to the target's true class mix (cor).
    n_perm and n_boot only advance the random stream (by the draws of a permutation and a bootstrap check that are not
    reported), so the matched draws are the ones behind the paper's numbers."""
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run)
    clean, syn = _pool_counts(run_dir, [C["source"]]), _pool_counts(run_dir, C["synthetic"])
    if clean is None or syn is None:
        return []
    Ns = clean.cnt.sum(0) + 1
    Cs = Ns / Ns.sum(1, keepdims=True)
    es = 1 - np.diag(Ns) / Ns.sum(0)
    for _ in range(n_perm):
        rng.permutation(K)
    sf = rng.permutation(syn.I) % FOLDS
    rows = []
    for cond in C["natural"]:
        nat = _pool_counts(run_dir, [cond])
        if nat is None:
            continue
        nf = rng.permutation(nat.I) % FOLDS
        D = []
        for _ in range(draws):
            ni, si, kept = matched_ids(nat.rate, syn.rate, rng)
            if len(ni) < 10:
                continue
            bn = np.bincount(ni, minlength=nat.I).astype(float); bs = np.bincount(si, minlength=syn.I).astype(float)
            wn, ws = _class_weights(nat, syn, bn, bs)
            D.append((*_evaluate(nat, bn, wn, nf, Cs, es), *_evaluate(syn, bs, ws, sf, Cs, es), kept))
        for _ in range(n_boot):
            rng.integers(0, nat.I, nat.I); rng.integers(0, syn.I, syn.I)
        if not D:
            continue
        for j, est in ((0, "cv"), (1, "in")):
            rn, rs = np.array([d[j] for d in D]), np.array([d[2 + j] for d in D])
            rows.append(dict(run=run, cond=cond, est=est, draws=len(D), rec_nat_src=rn[:, 0].mean(),
                             rec_nat_cor=rn[:, 1].mean(), rec_syn_src=rs[:, 0].mean(), rec_syn_cor=rs[:, 1].mean(),
                             kept=np.mean([d[4] for d in D])))
    return rows


# ------------------------------------------------------------------------------------------- shared errors
def error_overlap(run_dirs: list, conds: list[str]) -> pd.DataFrame:
    """Per condition and pair of models: share of the pair's error mass on pixels both get wrong (shared), the share of
    that with the same wrong class (same_class), and Cohen's kappa of the two error indicators. The models' sampled
    pixels must be the same (they are: the pixels are drawn per image, independent of the model)."""
    names = [run_name(r) for r in run_dirs]
    rows = []
    for cond in conds:
        Z = [_npz(r, cond) for r in run_dirs]
        if any(z is None for z in Z):
            continue
        ref = Z[0]
        for z, n in zip(Z[1:], names[1:]):
            for k in ("img", "row", "col", "gt"):
                if not np.array_equal(z[k], ref[k]):
                    raise ValueError(f"{n} {cond}: pixels differ from {names[0]} ({k})")
        keep = ref["gt"].astype(np.int64) < K
        gt = ref["gt"].astype(np.int64)[keep]
        P = np.stack([z["pred"].astype(np.int64)[keep] for z in Z])
        E = P != gt[None]
        N = len(gt)
        for m, n in itertools.combinations(range(len(P)), 2):
            both = E[m] & E[n]
            same = P[m] == P[n]
            bs, bd, em, en = int((both & same).sum()), int((both & ~same).sum()), int(E[m].sum()), int(E[n].sum())
            pm, pn = em / N, en / N
            ce = pm * pn + (1 - pm) * (1 - pn)
            rows.append(dict(cond=cond, model_a=names[m], model_b=names[n], err_a=pm, err_b=pn,
                             shared=(2 * bs + bd) / max(em + en, 1), same_class=2 * bs / (2 * bs + bd) if bs + bd else np.nan,
                             kappa=((E[m] == E[n]).mean() - ce) / (1 - ce) if ce < 1 else np.nan))
    return pd.DataFrame(rows)
