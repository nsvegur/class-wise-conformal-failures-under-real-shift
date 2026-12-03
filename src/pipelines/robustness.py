"""Section 7 robustness checks: the repair with labelled and test images from different recordings.

For each target, label budget and draw, the labelled images are drawn in two ways from one random stream:
  random    m images at random, the rest are test images (as in section 6)
  sequence  whole recordings are taken at random until they hold m images; m labelled images are drawn from them and
            the test images are those of the other recordings only
Both splits are scored with the same methods, so the difference is the cost of near-duplicate frames.

Methods: pixel level src, tgt, repair_25, repair_cv, repair_cv_cls, oracle; image level src_crc, repair_crc_20,
oracle_crc (names as in src/pipelines/repair.py).
"""
from __future__ import annotations

import numpy as np

from ..conformal import baselines as B
from ..conformal.class_conditional import SortedPrior, mondrian_thresholds
from ..conformal.repair import choose_prior_weight, repair_thresholds_per_class
from ..conformal.risk_control import PriorCRC, fit_crc
from ..data.pixels import K, _stem, load_pixels
from ..evaluation.coverage import class_coverage, image_level_summary, summarise
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name


def split(groups: np.ndarray, I: int, m: int, rng: np.random.Generator, mode: str):
    """(labelled, test) image indices for one draw."""
    if mode == "random":
        lab = rng.choice(I, m, replace=False)
        return lab, np.setdiff1d(np.arange(I), lab)
    taken, n = [], 0
    for g in rng.permutation(np.unique(groups)):
        taken.append(g)
        n += int((groups == g).sum())
        if n >= m:
            break
    pool = np.flatnonzero(np.isin(groups, taken))
    return rng.choice(pool, m, replace=False), np.flatnonzero(~np.isin(groups, taken))


def image_groups(run_dir, cond: str, x, G: dict) -> np.ndarray:
    """Recording of each (compact) image of a loaded condition."""
    raw = np.load(f"{run_dir}/{_stem(cond)}.npz")["img"].astype(np.int64)[x.idx]  # original image index per pixel
    first = np.zeros(x.n_images, np.int64)
    first[x.img] = raw
    return np.asarray(G[_stem(cond)])[first]


def recording_split(run_dir, G: dict, alpha: float, budgets: list[int], draws: int, grid: list[int], n0_fixed: int,
                    W: float, min_px: int, min_px_img: int, min_imgs: int, tie: float = 0.25,
                    min_px_cv: int = 50) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    rng, rng_cv = rng_for(f"{run}_sequence"), rng_for(f"{run}_sequence_cv")
    src = load_pixels(run_dir, C["source"])
    if src is None:
        return []
    data = {c: load_pixels(run_dir, c) for c in C["natural"]}
    q_src = mondrian_thresholds(src.s, src.gt, K, alpha)
    q_src_crc = fit_crc([(src.s, src.gt, src.img, np.ones(src.n_images))], K, alpha, min_px_img)
    rows = []
    for cond in C["natural"]:
        x = data[cond]
        if x is None:
            continue
        groups = image_groups(run_dir, cond, x, G)
        parts = [src] + [data[c] for c in C["natural"] if c != cond and data[c] is not None]
        prior = SortedPrior(np.concatenate([p.s for p in parts]), np.concatenate([p.gt for p in parts]), K)
        prior_img = PriorCRC([(p.s, p.gt, p.img) for p in parts], K, min_px_img)
        I = x.n_images
        for m in budgets:
            for d in range(draws):
                for mode in ("random", "sequence"):
                    lab, test = split(groups, I, m, rng, mode)
                    lm, tm = np.isin(x.img, lab), np.isin(x.img, test)
                    sl, yl = x.s[lm], x.gt[lm]
                    _, li = np.unique(x.img[lm], return_inverse=True)
                    _, ti = np.unique(x.img[tm], return_inverse=True)
                    q_o = mondrian_thresholds(x.s[tm], x.gt[tm], K, alpha)
                    n0_dom, n0_cls, _ = choose_prior_weight(x, lm, prior, grid, alpha, rng_cv, min_px_cv, tie, min_px)
                    px = {"src": q_src, "tgt": B.target_only(sl, yl, q_src, K, alpha),
                          f"repair_{n0_fixed}": prior.thresholds(sl, yl, n0_fixed, alpha),
                          "oracle": np.where(np.isfinite(q_o), q_o, q_src),
                          "repair_cv": prior.thresholds(sl, yl, n0_dom, alpha),
                          "repair_cv_cls": repair_thresholds_per_class(sl, yl, prior, n0_cls, alpha)}
                    base = dict(run=run, cond=cond, m=m, draw=d, split=mode, n_test_img=len(test),
                                n_groups_test=len(np.unique(groups[test])))
                    for name, q in px.items():
                        cc = class_coverage(x.gt[tm], x.s[tm], np.where(np.isnan(q), np.inf, q), 1 - x.p[tm])
                        r = summarise(cc, alpha, min_px)
                        rows.append(dict(base, level="pixel", method=name, classes=r["classes"], short=r["mean_under"],
                                         set_size=r["set_size"], n0=n0_dom if name == "repair_cv" else np.nan))
                    q_oi = fit_crc([(x.s[tm], x.gt[tm], ti, np.ones(ti.max() + 1))], K, alpha, min_px_img)
                    im = {"src_crc": q_src_crc, f"repair_crc_{int(W)}": prior_img.thresholds(sl, yl, li, W, alpha),
                          "oracle_crc": np.where(np.isfinite(q_oi), q_oi, q_src_crc)}
                    for name, q in im.items():
                        r = image_level_summary(x.gt[tm], x.s[tm], ti, q, alpha, min_px_img, min_imgs)
                        size = float(((1 - x.p[tm]) <= q[None, :]).sum(1).mean())
                        rows.append(dict(base, level="image", method=name, classes=r["classes"], short=r["img_short"],
                                         set_size=size, n0=np.nan))
    return rows
