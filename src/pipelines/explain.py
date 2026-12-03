"""Section 5: why class-wise coverage breaks under natural shift.

1. Between-class error share (eta^2) at matched error rate and class mix.
2. Class-mix vs confusion decomposition of the error increase (full-resolution counts).
3. Confusion-change map.
"""
from __future__ import annotations

import numpy as np

from ..analysis.confusions import confusion_change
from ..analysis.decomposition import bootstrap_decompose
from ..analysis.matching import ImagePool, common_class_weights, eta2, matched_ids
from ..data.pixels import K, load_counts, load_pixels
from ..utils import config
from ..utils.seeding import rng_for
from .common import load_pooled, load_pooled_from, run_name, with_severities


def matched_eta2(run_dir, draws: int, bin_width: float, severities: list[int] | None = None,
                 severity_dir=None) -> list[dict]:
    """`severities` pools the corruptions at several severities (other severities read from severity_dir/<run>)."""
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run, "eta2")
    if severities:
        syn = load_pooled_from([run_dir] + ([f"{severity_dir}/{run}"] if severity_dir else []),
                               with_severities(C["synthetic"], severities))
    else:
        syn = load_pooled(run_dir, C["synthetic"])
    if syn is None:
        return []
    S = ImagePool(syn)
    rows = []
    for cond in C["natural"]:
        x = load_pixels(run_dir, cond)
        if x is None:
            continue
        N = ImagePool(x)
        gaps, en, es, kept = [], [], [], []
        for _ in range(draws):
            ni, si, k = matched_ids(N.rate, S.rate, rng, bin_width)
            kept.append(k)
            if len(ni) < 10:
                continue
            a, b = N.pixel_index(ni), S.pixel_index(si)
            wa, wb = common_class_weights(N.pred[a], S.pred[b], K)
            en.append(eta2(N.pred[a], N.err[a], K, wa)); es.append(eta2(S.pred[b], S.err[b], K, wb))
            gaps.append(en[-1] - es[-1])
        lo, hi = np.percentile(gaps, [2.5, 97.5]) if gaps else (np.nan, np.nan)
        rows.append(dict(run=run, cond=cond, eta_nat_raw=eta2(N.pred, N.err, K), eta_syn_raw=eta2(S.pred, S.err, K),
                         eta_nat=np.mean(en) if en else np.nan, eta_syn=np.mean(es) if es else np.nan,
                         gap=np.mean(gaps) if gaps else np.nan, gap_lo=lo, gap_hi=hi, kept=np.mean(kept)))
    return rows


def class_mix_vs_confusion(run_dir, draws: int, min_gap: float = 0.02) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng = rng_for(run, "regimes")
    src = load_counts(run_dir, C["source"])
    if src is None:
        return []
    rows = []
    for cond in C["natural"] + C["synthetic"] + [C["no_shift_control"]]:
        tgt = load_counts(run_dir, cond)
        if tgt is None:
            continue
        pt, lo, hi = bootstrap_decompose(src, tgt, draws, rng, min_gap)
        kind = "natural" if cond in C["natural"] else "synthetic" if cond in C["synthetic"] else "control"
        rows.append(dict(run=run, cond=cond, kind=kind, **{k: float(v) for k, v in pt.items()}, conf_lo=lo, conf_hi=hi))
    return rows


def confusion_map(run_dir) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    names = C["class_names"]
    pooled = lambda conds: sum((c.sum(0)[:K, :K] for c in (load_counts(run_dir, x) for x in conds) if c is not None),
                               np.zeros((K, K)))
    S = pooled([C["source"]])
    rows = []
    for cond in C["natural"] + ["syn_pooled", C["no_shift_control"]]:
        T = pooled(C["synthetic"] if cond == "syn_pooled" else [cond])
        if T.sum() == 0:
            continue
        d, conc = confusion_change(S, T)
        Ps, Pt = S / np.maximum(S.sum(1, keepdims=True), 1), T / np.maximum(T.sum(1, keepdims=True), 1)
        rows += [dict(run=run, cond=cond, true=names[t], pred=names[p], c_src=Ps[t, p], c_tgt=Pt[t, p], delta=d[t, p],
                      conc5=conc) for t in range(K) for p in range(K) if t != p]
    return rows


def regions_per_image(run_dir) -> list[dict]:
    """Per-image whole-wrong-region statistics of one model (from the inference step's <cond>_regions.csv files),
    with the per-image error rate; the input of the matched comparison in Figure 6 (src/analysis/regions.py)."""
    import pandas as pd
    from pathlib import Path
    run = run_name(run_dir)
    model = run.replace("_cityscapes_pretrained", "").replace("_cityscapes", "_moe")
    rows = []
    for f in sorted(Path(run_dir).glob("*_regions.csv")):
        t = pd.read_csv(f)
        t = t[t.n_lab > 0].assign(cond=f.name[: -len("_regions.csv")], model=model, err=lambda z: z.n_wrong / z.n_lab)
        rows += t.to_dict("records")
    return rows
