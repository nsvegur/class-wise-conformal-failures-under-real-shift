"""Appendix "Label mapping and shared errors": how often a wrong region is wrong in most other models.

From the dense prediction maps of all models on the same images (<dense>/<run>/<cond>.npz with pred and gt, shape
(n, H, W), gt 255 where unlabelled), for each model: its predicted segments (connected components of one predicted
class, src.analysis.regions.segments) with >= min_seg labelled pixels that are wholly wrong (more than half of their
labelled pixels wrong). A wrong segment is a majority error when, on more than half of its wrong pixels, at least
`majority` of the other models predict the same (wrong) class.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .regions import segments


def majority_wrong(dense_dir: str, runs: list[str], cond: str, num_classes: int, min_seg: int = 100,
                   majority: int = 7) -> pd.DataFrame:
    Z = [np.load(f"{dense_dir}/{r}/{cond}.npz") for r in runs]
    P = np.stack([z["pred"] for z in Z])
    gt = Z[0]["gt"]
    for r, z in zip(runs[1:], Z[1:]):
        if not np.array_equal(z["gt"], gt):
            raise ValueError(f"{r} {cond}: labels differ")
    rows = []
    for i in range(P.shape[1]):
        Pi, g = P[:, i].astype(np.int64), gt[i].astype(np.int64)
        v = g < num_classes
        votes = np.stack([(Pi == k).sum(0) for k in range(num_classes)])
        for m, run in enumerate(runs):
            p = Pi[m]
            same = np.take_along_axis(votes, np.minimum(p, num_classes - 1)[None], 0)[0] - 1
            same = np.where(p < num_classes, same, 0)  # a "no class" prediction (255) has no supporters
            seg, scls = segments(p.astype(np.uint8))
            s, wr = seg[v], (p != g)[v]
            nl = np.bincount(s, minlength=len(scls))
            nw = np.bincount(s, weights=wr, minlength=len(scls))
            cons = np.bincount(s, weights=wr & (same[v] >= majority), minlength=len(scls)) / np.maximum(nw, 1)
            wrong = (nl >= min_seg) & (nw > 0.5 * nl)
            rows.append(dict(run=run, cond=cond, img=i, wrong_segments=int(wrong.sum()),
                             majority_wrong=int((wrong & (cons > 0.5)).sum())))
    return pd.DataFrame(rows)
