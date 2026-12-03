"""Qualitative figure: where clean-calibrated class-wise sets miss the true class on a real-shift image vs a
synthetic image with the same error rate, and what the repair (natural prior + 20 labelled target images) changes.

Images are chosen by a fixed rule, not by hand:
  focus class       the class whose coverage drops most on real vs synthetic images with matched error (5-20%)
  real-shift rows   per natural condition, the unlabelled image at the median error rate among images with >= 5%
                    of their labelled pixels in the focus class
  synthetic rows    for each real row, the Cityscapes-C image (pooled corruptions, >= 5% focus class) whose error
                    rate is closest
At matched error rates, real and synthetic images miss about the same share of pixels; the difference is in which
classes are missed, so missed pixels are drawn in the colour of their true class.
Thresholds come from the stored sampled pixels (as in sections 4 and 6); only the shown images are run on the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..conformal.class_conditional import SortedPrior, mondrian_thresholds
from ..conformal.repair import choose_prior_weight
from ..data.datasets.common import collate
from ..data.pixels import K, load_pixels
from ..utils import config
from ..utils.seeding import rng_for

LABELLED_IMAGES = 20


def _error_rates(run_dir: Path, cond: str) -> np.ndarray:
    c = np.load(run_dir / f"{cond}_probs.npz")["counts"].astype(float)
    tot = c.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, 1 - np.trace(c, axis1=1, axis2=2) / tot, np.nan)


def _raw_images(run_dir: Path, cond: str, x) -> np.ndarray:
    """Dataset index of every stored pixel of x (load_pixels renumbers images)."""
    return np.load(run_dir / f"{cond}.npz")["img"][x.idx]


def _repaired(run, run_dir, cond, x, prior, alpha, P):
    """Repair thresholds for one target from 20 labelled images; returns (thresholds, labelled dataset indices)."""
    R = P["repair"]
    rng = rng_for(run, cond, "qualitative")
    lab = rng.choice(x.n_images, LABELLED_IMAGES, replace=False)
    lm = np.isin(x.img, lab)
    n0, _, _ = choose_prior_weight(x, lm, prior, R["prior_weight_grid"], alpha, rng_for(run, cond, "qualitative", "cv"),
                                   R["crossfit_min_pixels"], R["crossfit_tie"], P["min_pixels_per_class"])
    return prior.thresholds(x.s[lm], x.gt[lm], n0, alpha), set(np.unique(_raw_images(run_dir, cond, x)[lm]).tolist())


@torch.no_grad()
def _panel(model, ds, i, q_clean, q_rep, device):
    img, lbl = ds[i]
    logits = model(collate([(img, lbl)])[0].to(device))[0][0]
    p = torch.softmax(logits.float(), 0).cpu().numpy()  # (K, H, W)
    gt = np.asarray(lbl)
    valid = gt < K
    g = np.where(valid, gt, 0)
    s_true = 1 - np.take_along_axis(p, g[None], 0)[0]
    miss = lambda q: valid & (s_true > q[g])
    size = lambda q: ((1 - p) <= q[:, None, None]).sum(0)
    return dict(image=np.asarray(img, np.uint8), gt=gt.astype(np.uint8), pred=p.argmax(0).astype(np.uint8),
                miss_clean=miss(q_clean), miss_repair=miss(q_rep), size_clean=size(q_clean).astype(np.uint8),
                size_repair=size(q_rep).astype(np.uint8))


def _class_share(run_dir: Path, cond: str, k: int) -> np.ndarray:
    c = np.load(run_dir / f"{cond}_probs.npz")["counts"].astype(float)
    tot = c.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, c[:, k, :].sum(1) / tot, 0.0)


def focus_class(data, natural, synthetic, q, min_px, window=(0.05, 0.2)) -> int:
    """Class with the largest coverage drop on real vs synthetic images whose error rate lies in `window`."""
    def cov(conds):
        H, T = np.zeros(K), np.zeros(K)
        for c in conds:
            x = data[c]
            if x is None:
                continue
            e = np.bincount(x.img, x.pred != x.gt) / np.bincount(x.img)
            m = ((e >= window[0]) & (e < window[1]))[x.img]
            H += np.bincount(x.gt[m], (x.s <= q[x.gt])[m], K); T += np.bincount(x.gt[m], minlength=K)
        return H / np.maximum(T, 1), T
    cn, tn = cov(natural)
    cs, ts = cov(synthetic)
    return int(np.argmax(np.where((tn >= min_px) & (ts >= min_px), cs - cn, -np.inf)))


def qualitative(run: str, signals_dir: Path, natural=("acdc_rain", "bdd_val"), device=None, min_share=0.05) -> dict:
    from ..data.conditions import build_conditions
    from ..models import load_model
    from ..models.registry import device as default_device
    C, P = config.conditions(), config.paper()
    alpha = P["alpha"]
    run_dir = Path(signals_dir) / run
    src = load_pixels(run_dir, C["source"])
    q_clean = mondrian_thresholds(src.s, src.gt, K, alpha)
    data = {c: load_pixels(run_dir, c) for c in C["natural"] + C["synthetic"]}
    k = focus_class(data, C["natural"], C["synthetic"], q_clean, P["min_pixels_per_class"])
    datasets = dict(build_conditions())
    device = device or default_device()
    model = load_model(run, device)

    def prior_for(cond):
        parts = [src] + [data[c] for c in C["natural"] if c != cond and data[c] is not None]
        return SortedPrior(np.concatenate([p.s for p in parts]), np.concatenate([p.gt for p in parts]), K)

    def row(cond, i, kind, q_rep):
        err = _error_rates(run_dir, cond)[i]
        return dict(cond=cond, index=int(i), err=float(err), kind=kind,
                    **_panel(model, datasets[cond], i, q_clean, q_rep, device))

    syn = {c: (_error_rates(run_dir, c), _class_share(run_dir, c, k)) for c in C["synthetic"]}
    syn_rep = {}
    rows = []
    for cond in natural:
        x = data[cond]
        q_rep, labelled = _repaired(run, run_dir, cond, x, prior_for(cond), alpha, P)
        err, share = _error_rates(run_dir, cond), _class_share(run_dir, cond, k)
        cand = [i for i in np.flatnonzero(np.isfinite(err) & (share >= min_share)) if i not in labelled]
        med = np.median(err[cand])
        i = min(cand, key=lambda j: abs(err[j] - med))
        rows.append(row(cond, i, "real", q_rep))
        best = min(((c, j) for c, (e, s) in syn.items() for j in np.flatnonzero(np.isfinite(e) & (s >= min_share))),
                   key=lambda cj: abs(syn[cj[0]][0][cj[1]] - err[i]))
        c = best[0]
        if c not in syn_rep:
            syn_rep[c] = _repaired(run, run_dir, c, data[c], prior_for(c), alpha, P)[0]
        rows.append(row(c, best[1], "synthetic", syn_rep[c]))
    return {"run": run, "focus_class": k, "rows": rows}
