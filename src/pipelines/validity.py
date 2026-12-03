"""Section 3/4 check: does clean class-wise calibration hold its target when nothing shifts?

The clean Cityscapes images (calibration set and no-shift control, 400 images) are pooled and split at random by
image into calibration and test sets of the paper's sizes, many times. Images are the exchangeable unit, so these
random splits are exchangeable by construction; pixels are not, which is why the spread across splits, and not a
Beta distribution over pixels, is the reference for what chance alone does.

Per split and class: pixel-level coverage of class-wise conformal thresholds, and image-level coverage (mean over
qualifying images of the share of the class's pixels covered) of class-wise conformal risk control. The fixed split
of the paper (calibration images 0-249 against the control from other cities) is scored the same way, so it can be
placed inside the random-split distribution.

Outputs, per model run:
  validity_class   one row per class: mean, 5th and 95th percentile of coverage over random splits, and the fixed
                   split's coverage (pixel and image level)
  validity_split   one row per split (split = -1 is the fixed split): mean shortfall over classes and the number of
                   classes more than 3 points below the target (pixel and image level)
"""
from __future__ import annotations

import numpy as np

from ..conformal.class_conditional import mondrian_thresholds
from ..conformal.risk_control import fit_crc
from ..data.pixels import K, concat, load_pixels
from ..evaluation.coverage import class_coverage, per_image_class_coverage
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name


def _score(x, cal_mask, alpha, min_px, min_px_img, min_imgs):
    """Per-class pixel coverage (nan below min_px test pixels) and image-level coverage on the complement."""
    te = ~cal_mask
    q = mondrian_thresholds(x.s[cal_mask], x.gt[cal_mask], K, alpha)
    cc = class_coverage(x.gt[te], x.s[te], np.where(np.isnan(q), np.inf, q))
    pix = np.where(cc.n >= min_px, 100 * cc.cov, np.nan)
    _, ci = np.unique(x.img[cal_mask], return_inverse=True)
    _, ti = np.unique(x.img[te], return_inverse=True)
    qc = fit_crc([(x.s[cal_mask], x.gt[cal_mask], ci, np.ones(ci.max() + 1))], K, alpha, min_px_img)
    img = 100 * per_image_class_coverage(x.gt[te], x.s[te], ti, qc, min_px_img, min_imgs)
    return pix, img


def _split_row(run, split, pix, img, alpha):
    t = 100 * (1 - alpha)
    row = dict(run=run, split=split)
    for name, cov in (("pix", pix), ("img", img)):
        ok = np.isfinite(cov)
        row[f"{name}_short"] = float(np.maximum(t - cov[ok], 0).mean()) if ok.any() else np.nan
        row[f"{name}_lose3"] = int((t - cov[ok] > 3).sum())
        row[f"{name}_classes"] = int(ok.sum())
    return row


def no_shift_validity(run_dir, alpha: float, splits: int, min_px: int, min_px_img: int,
                      min_imgs: int) -> tuple[list[dict], list[dict]]:
    run, C = run_name(run_dir), config.conditions()
    src, ctl = load_pixels(run_dir, C["source"]), load_pixels(run_dir, C["no_shift_control"])
    if src is None or ctl is None:
        return [], []
    x = concat([src, ctl])
    I, n_cal = x.n_images, src.n_images
    rng = rng_for(run, "validity")
    split_rows, P, G = [], [], []
    for sp in range(splits):
        cal = rng.permutation(I)[:n_cal]
        pix, img = _score(x, np.isin(x.img, cal), alpha, min_px, min_px_img, min_imgs)
        P.append(pix); G.append(img)
        split_rows.append(_split_row(run, sp, pix, img, alpha))
    fpix, fimg = _score(x, x.img < n_cal, alpha, min_px, min_px_img, min_imgs)
    split_rows.append(_split_row(run, -1, fpix, fimg, alpha))
    P, G = np.array(P), np.array(G)
    class_rows = []
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for name, A, fixed in (("pix", P, fpix), ("img", G, fimg)):
                mean = np.nanmean(A, 0)
                lo, hi = np.nanpercentile(A, [5, 95], axis=0)
                ok = np.isfinite(A).mean(0)
                for k in range(K):
                    class_rows.append(dict(run=run, level=name, cls=k, mean=mean[k], p05=lo[k], p95=hi[k],
                                           share_scored=ok[k], fixed=fixed[k]))
    return class_rows, split_rows
