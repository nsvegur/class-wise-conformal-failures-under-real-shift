"""Section 4: how class-wise coverage behaves under natural and synthetic shift.

1. Per-class coverage of thresholds calibrated on clean Cityscapes, on every condition (with image-bootstrap intervals).
2. Matched comparison: class-wise coverage loss on natural vs pooled synthetic images at the same per-image error rate.
"""
from __future__ import annotations

import numpy as np

from ..analysis.matching import ImagePool, matched_ids
from ..conformal.class_conditional import mondrian_thresholds
from ..data.pixels import K, load_pixels
from ..evaluation.coverage import bootstrap_class_coverage
from ..utils import config
from ..utils.seeding import rng_for
from .common import load_pooled, load_pooled_from, run_name, with_severities


def class_coverage_table(run_dir, alpha: float, draws: int) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run)
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    q = mondrian_thresholds(src.s, src.gt, K, alpha)
    targets = [(c, [c]) for c in C["natural"] + C["noise"] + C["foggy"] + C["synthetic"]
               + [C["no_shift_control"], C["source"]]] + [("syn_pooled", C["synthetic"])]
    rows = []
    for name, conds in targets:
        x = load_pooled(run_dir, conds)
        if x is None:
            continue
        tot, cov, lo, hi = bootstrap_class_coverage(x.gt, x.s, x.img, q, draws, rng)
        rows += [dict(run=run, target=name, cls=k, px=tot[k], cov=cov[k], lo=lo[k], hi=hi[k]) for k in range(K)]
    return rows


def _loss(cov, ok, alpha):
    return float(np.maximum(100 * (1 - alpha) - cov[ok], 0).mean()) if ok.any() else np.nan


def _class_cov(pool: ImagePool, ix, q):
    gt, s = pool.gt[ix], pool.s[ix]
    n = np.bincount(gt, minlength=K)
    c = np.bincount(gt, weights=(s <= q[gt]).astype(float), minlength=K)
    return 100 * c / np.maximum(n, 1), n


def matched_coverage_loss(run_dir, alpha: float, draws: int, bin_width: float, min_px: int,
                          synthetic: list[str] | None = None, severities: list[int] | None = None,
                          severity_dir=None) -> list[dict]:
    """Per natural condition and draw: mean per-class coverage loss on matched natural vs matched synthetic images
    (classes with >= min_px pixels on both sides). `severities` pools the corruptions at several severities (both
    pools, severity-major order); severities other than 3 are read from
    `severity_dir/<run>` when they are not in the run folder."""
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run)
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    q = mondrian_thresholds(src.s, src.gt, K, alpha)
    pools = {}
    dirs = [run_dir] + ([f"{severity_dir}/{run}"] if severity_dir else [])
    sev = (lambda cs: with_severities(cs, severities)) if severities else (lambda cs: cs)
    for name, conds in (("syn", sev(synthetic or C["synthetic"])), ("noise", sev(C["noise"]))):
        x = load_pooled_from(dirs, conds)
        if x is not None:
            pools[name] = ImagePool(x)
    rows = []
    for cond in C["natural"]:
        x = load_pixels(run_dir, cond)
        if x is None:
            continue
        nat = ImagePool(x)
        for pname, S in pools.items():
            for d in range(draws):
                ni, si, kept = matched_ids(nat.rate, S.rate, rng, bin_width)
                r = dict(run=run, cond=cond, pool=pname, draw=d, n_img=len(ni), kept=kept)
                if len(ni) >= 2:
                    cn, nn = _class_cov(nat, nat.pixel_index(ni), q)
                    cs, ns = _class_cov(S, S.pixel_index(si), q)
                    ok = (nn >= min_px) & (ns >= min_px)
                    r.update(loss_nat=_loss(cn, ok, alpha), loss_syn=_loss(cs, ok, alpha), classes=int(ok.sum()),
                             err_nat=float(nat.rate[ni].mean()), err_syn=float(S.rate[si].mean()))
                    r["gap"] = r["loss_nat"] - r["loss_syn"]
                rows.append(r)
    return rows
