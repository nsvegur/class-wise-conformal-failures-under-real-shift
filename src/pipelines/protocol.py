"""Section 7: does the effect come from labelling differences? Splits the natural targets by annotation protocol
(ACDC uses the Cityscapes protocol; BDD100K, Mapillary and IDD are remapped to its classes) and summarises, per model,
the measurements of sections 4-6 on each group. Reads the outputs of measure_coverage, explain_shift and repair."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils import config


def by_protocol(outputs: Path, alpha: float, min_px: int, budget: int = 20) -> pd.DataFrame:
    C = config.conditions()
    group = C["label_protocol"]
    mc = pd.read_csv(outputs / "measure_coverage/matched_coverage.csv")
    cc = pd.read_csv(outputs / "measure_coverage/class_coverage.csv")
    dc = pd.read_csv(outputs / "explain_shift/decomposition.csv")
    rp = pd.read_csv(outputs / "repair/repair_pixel.csv")
    short = lambda cov: (100 * (1 - alpha) - 100 * cov).clip(lower=0)
    parts = {
        "clean_short": cc[cc.target.isin(group) & (cc.px >= min_px)].assign(v=lambda z: short(z["cov"]))
        .assign(cond=lambda z: z.target),
        "matched_gap": mc[(mc.pool == "syn") & mc.cond.isin(group)].rename(columns={"gap": "v"}),
        "confusion_share": dc[dc.cond.isin(group)].rename(columns={"conf_share": "v"}),
        "repair_short": rp[rp.cond.isin(group) & (rp.m == budget) & (rp.method == "repair_cv")]
        .rename(columns={"mean_under": "v"}),
        "oracle_size": rp[rp.cond.isin(group) & (rp.m == budget) & (rp.method == "oracle")].rename(columns={"set_size": "v"}),
        "repair_size": rp[rp.cond.isin(group) & (rp.m == budget) & (rp.method == "repair_cv")].rename(columns={"set_size": "v"}),
    }
    rows = []
    for name, d in parts.items():
        d = d.assign(protocol=d.cond.map(group))
        # per model: mean over draws and classes within a condition, then over the group's conditions
        per_cond = d.groupby(["run", "protocol", "cond"]).v.mean()
        rows.append(per_cond.groupby(["run", "protocol"]).mean().rename(name))
    return pd.concat(rows, axis=1).reset_index()


def summary(per_model: pd.DataFrame) -> pd.DataFrame:
    g = per_model.groupby("protocol")
    out = g[[c for c in per_model.columns if c not in ("run", "protocol")]].mean()
    out["models_gap_positive"] = g.matched_gap.apply(lambda v: f"{int((v > 0).sum())}/{len(v)}")
    out["models_confusion_ge_0.9"] = g.confusion_share.apply(lambda v: f"{int((v >= 0.9).sum())}/{len(v)}")
    return out.reset_index()
