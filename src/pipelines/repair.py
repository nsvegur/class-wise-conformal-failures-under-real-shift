"""Section 6: restoring class-wise coverage on a natural target with a natural prior and a few labelled images.

For each target condition and label budget m, `draws` random sets of m labelled target images are drawn; every method
is fitted on them and evaluated on the target's remaining images. All methods see the same draws, and the draws
depend only on the run name and the loop order, so reruns give the same numbers.

Methods (pixel level, LAC score unless noted):
  src            clean-calibrated class-wise thresholds (no adaptation)
  tgt            class-wise conformal on the labelled target pixels (source threshold where too few)
  han_pac        Han et al. (2026) PAC thresholds on the labelled target pixels (full set where too few)
  prior_only     the natural prior alone (no target labels)
  pool_equal     natural prior + labelled target pixels pooled with weight 1 each (n0 = number of prior pixels)
  clean_25, syn_25, natds_25   prior ablations with fixed weight 25: clean Cityscapes only; clean + synthetic
                 corruptions; natural prior with the target's whole dataset left out
  tgt_inf        class-wise conformal on the labelled target pixels, full set where too few (Han et al. 2026)
  repair_<n0>    natural prior with fixed weight n0 + labelled target pixels
  repair_cv      the same with the weight chosen by cross-fitting (the method in the main text)
  repair_cv_cls  the same with one cross-fitted weight per class
  marginal_tgt   one threshold for all classes on the labelled target pixels
  temp, ctemp    clean class-wise thresholds after temperature / per-class temperature scaling fitted on the labels
  union, multienv_<d>, resized, clustered, aps_src, aps_repair   further baselines (with --extras); multienv_<d>
                 is the (1 - d) quantile over per-environment thresholds, resized is Duchi et al. (2025)
  oracle         class-wise conformal on the evaluation pixels themselves (a reference, not a method)
"""
from __future__ import annotations

import numpy as np

from ..conformal import baselines as B
from ..conformal.class_conditional import SortedPrior, mondrian_thresholds
from ..conformal.marginal import conformal_quantile
from ..conformal.repair import choose_prior_weight, repair_thresholds_per_class
from ..conformal.risk_control import PriorCRC, fit_crc
from ..conformal.scores import aps_all
from ..data.pixels import K, load_pixels
from ..evaluation.coverage import class_coverage, image_level_summary, summarise
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name


def pixel_repair(run_dir, alpha: float, budgets: list[int], draws: int, fixed_weights: list[int],
                 grid: list[int], min_px: int, extras: bool = False, tie: float = 0.25, min_px_cv: int = 50) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    targets = C["natural"] + [C["no_shift_control"]]
    data = {c: load_pixels(run_dir, c) for c in targets}
    syn = [z for z in (load_pixels(run_dir, c) for c in C["synthetic"]) if z is not None]
    dataset_of = C["dataset_of"]
    sorted_of = lambda ps: SortedPrior(np.concatenate([p.s for p in ps]), np.concatenate([p.gt for p in ps]), K)
    prior_clean, prior_syn = sorted_of([src]), sorted_of([src] + syn)
    q_src = mondrian_thresholds(src.s, src.gt, K, alpha)
    logp = lambda x: np.log(np.clip(x.p, 1e-12, 1))
    if extras:
        src_aps = aps_all(src.p)
        qa_src = mondrian_thresholds(src_aps[np.arange(len(src.gt)), src.gt], src.gt, K, alpha)
        clusters = B.class_clusters(src.s, src.gt, K)
    rng = rng_for(run)  # one stream over targets x budgets x draws; dataset_out_crossfit relies on this order
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None:
            continue
        others = [data[c] for c in C["natural"] if c != cond and data[c] is not None]
        parts = [src] + others
        prior = SortedPrior(np.concatenate([p.s for p in parts]), np.concatenate([p.gt for p in parts]), K)
        n_prior = prior.counts().astype(float)
        prior_natds = sorted_of([src] + [data[c] for c in C["natural"] if data[c] is not None and
                                         (cond == C["no_shift_control"] or dataset_of[c] != dataset_of[cond])])
        q_prior = mondrian_thresholds(np.concatenate([p.s for p in parts]), np.concatenate([p.gt for p in parts]), K, alpha)
        if extras:
            envs = [(p.s, p.gt) for p in parts]
            q_union, q_menv = B.union(envs, K, alpha), {d: B.multi_environment(envs, K, alpha, d) for d in (0.2, 0.3)}
            x_aps = aps_all(x.p)
            sa = x_aps[np.arange(len(x.gt)), x.gt]
            pa = [aps_all(p.p) for p in parts]
            prior_aps = SortedPrior(np.concatenate([a[np.arange(len(p.gt)), p.gt] for a, p in zip(pa, parts)]),
                                    np.concatenate([p.gt for p in parts]), K)
        I = x.n_images
        for m in budgets:
            if m > I // 2:
                continue
            for d in range(draws):
                lab = rng.choice(I, m, replace=False)
                lm = np.isin(x.img, lab)
                tm = ~lm
                sl, yl = x.s[lm], x.gt[lm]
                meth = {"src": q_src, "tgt": B.target_only(sl, yl, q_src, K, alpha), "han_pac": B.han_pac(sl, yl, K, alpha),
                        "prior_only": q_prior, "marginal_tgt": np.full(K, conformal_quantile(sl, alpha))}
                for n0 in fixed_weights:
                    meth[f"repair_{n0}"] = prior.thresholds(sl, yl, n0, alpha)
                n0_dom, n0_cls, _ = choose_prior_weight(x, lm, prior, grid, alpha, rng_for(run, cond, m, d, "cv"),
                                                        min_px_cv, tie, min_px)
                meth["repair_cv"] = prior.thresholds(sl, yl, n0_dom, alpha)
                meth["repair_cv_cls"] = repair_thresholds_per_class(sl, yl, prior, n0_cls, alpha)
                meth["pool_equal"] = repair_thresholds_per_class(sl, yl, prior, n_prior, alpha)
                meth["tgt_inf"] = mondrian_thresholds(sl, yl, K, alpha)
                for name, pr in (("clean_25", prior_clean), ("syn_25", prior_syn), ("natds_25", prior_natds)):
                    meth[name] = pr.thresholds(sl, yl, 25, alpha)
                q_o = mondrian_thresholds(x.s[tm], x.gt[tm], K, alpha)
                meth["oracle"] = np.where(np.isfinite(q_o), q_o, q_src)
                if extras:
                    meth["union"] = q_union
                    for dd, q in q_menv.items():
                        meth[f"multienv_{dd}"] = q
                    meth["clustered"] = B.clustered(sl, yl, clusters, q_src, alpha)
                    meth["resized"] = B.resized(sl, yl, envs, K, alpha, rng_for(run, cond, m, d, "resized"))
                evals = {name: (x.s[tm], 1 - x.p[tm], q) for name, q in meth.items()}
                if extras:
                    evals["aps_src"] = (sa[tm], x_aps[tm], qa_src)
                    evals["aps_repair"] = (sa[tm], x_aps[tm], prior_aps.thresholds(sa[lm], yl, 25, alpha))
                    for name, T in (("temp", B.fit_temperature(logp(x)[lm], yl)),
                                    ("ctemp", B.fit_class_temperature(logp(x)[lm], yl, K))):
                        Tb = T if np.ndim(T) == 0 else T[None, :]
                        ps = B.softmax_T(logp(src), Tb)
                        pt = B.softmax_T(logp(x)[tm], Tb)
                        q = mondrian_thresholds(1 - ps[np.arange(len(src.gt)), src.gt], src.gt, K, alpha)
                        evals[name] = (1 - pt[np.arange(tm.sum()), x.gt[tm]], 1 - pt, q)
                for name, (s_eval, set_scores, q) in evals.items():
                    cc = class_coverage(x.gt[tm], s_eval, np.where(np.isnan(q), np.inf, q), set_scores)
                    rows.append(dict(run=run, cond=cond, m=m, draw=d, method=name,
                                     n0=(n0_dom if name == "repair_cv" else np.nan), **summarise(cc, alpha, min_px)))
    return rows


def dataset_out_crossfit(run_dir, alpha: float, budgets: list[int], draws: int, grid: list[int], min_px: int,
                         tie: float = 0.25, min_px_cv: int = 50, budget: int = 20) -> list[dict]:
    """The repair with the target's whole dataset left out of the prior, at the cross-fitted weight.

    Reuses the label draws of pixel_repair (same stream and loop order) and keeps the targets whose dataset has other
    test sets (the ACDC splits); repair_cv is recomputed on the same draws for comparison."""
    run, C = run_name(run_dir), config.conditions()
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    targets = C["natural"] + [C["no_shift_control"]]
    data = {c: load_pixels(run_dir, c) for c in targets}
    ds = C["dataset_of"]
    rng = rng_for(run)
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None:
            continue
        keep = cond in C["natural"] and sum(ds[c] == ds[cond] for c in C["natural"]) > 1
        if keep:
            full = [src] + [data[c] for c in C["natural"] if c != cond and data[c] is not None]
            out = [src] + [data[c] for c in C["natural"] if data[c] is not None and ds[c] != ds[cond]]
            priors = {name: SortedPrior(np.concatenate([p.s for p in ps]), np.concatenate([p.gt for p in ps]), K)
                      for name, ps in (("repair_cv", full), ("natds_cv", out))}
        I = x.n_images
        for m in budgets:
            if m > I // 2:
                continue
            for d in range(draws):
                lab = rng.choice(I, m, replace=False)
                if not keep or m != budget:
                    continue
                lm = np.isin(x.img, lab)
                tm = ~lm
                sl, yl = x.s[lm], x.gt[lm]
                for name, prior in priors.items():
                    n0, _, _ = choose_prior_weight(x, lm, prior, grid, alpha, rng_for(run, cond, m, d, "cv"),
                                                   min_px_cv, tie, min_px)
                    cc = class_coverage(x.gt[tm], x.s[tm], prior.thresholds(sl, yl, n0, alpha), 1 - x.p[tm])
                    rows.append(dict(run=run, cond=cond, m=m, draw=d, method=name, n0=n0, **summarise(cc, alpha, min_px)))
    return rows


def image_repair(run_dir, alpha: float, budgets: list[int], draws: int, n0: float, min_px_img: int,
                 min_imgs: int) -> list[dict]:
    """Image-level (conformal risk control) version: target-only, natural prior + labels, oracle."""
    run, C = run_name(run_dir), config.conditions()
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    targets = C["natural"] + [C["no_shift_control"]]
    data = {c: load_pixels(run_dir, c) for c in targets}
    ones = lambda z: np.ones(z.n_images)
    q_src = fit_crc([(src.s, src.gt, src.img, ones(src))], K, alpha, min_px_img)
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None:
            continue
        parts = [src] + [data[c] for c in C["natural"] if c != cond and data[c] is not None]
        prior = PriorCRC([(p.s, p.gt, p.img) for p in parts], K, min_px_img)
        I = x.n_images
        for m in budgets:
            if m > I // 2:
                continue
            rng = rng_for(run, cond, f"img_m{m}")
            for d in range(draws):
                lab = rng.choice(I, m, replace=False)
                lm = np.isin(x.img, lab)
                tm = ~lm
                _, li = np.unique(x.img[lm], return_inverse=True)
                _, ti = np.unique(x.img[tm], return_inverse=True)
                q_t = fit_crc([(x.s[lm], x.gt[lm], li, np.ones(m))], K, alpha, min_px_img)
                q_o = fit_crc([(x.s[tm], x.gt[tm], ti, np.ones(ti.max() + 1))], K, alpha, min_px_img)
                meth = {"src_crc": q_src, "tgt_crc": np.where(np.isfinite(q_t), q_t, q_src),
                        f"repair_crc_{int(n0)}": prior.thresholds(x.s[lm], x.gt[lm], li, n0, alpha),
                        "oracle_crc": np.where(np.isfinite(q_o), q_o, q_src)}
                for name, q in meth.items():
                    r = image_level_summary(x.gt[tm], x.s[tm], ti, q, alpha, min_px_img, min_imgs)
                    size = float(((1 - x.p[tm]) <= q[None, :]).sum(1).mean())
                    rows.append(dict(run=run, cond=cond, m=m, draw=d, method=name, set_size=size, **r))
    return rows
