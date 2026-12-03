"""Appendix: share of a model's wrong regions that are wrong (with the same class) in most other models.

    python -m scripts.region_consensus --dense DIR [--runs RUN ...] [--out DIR] [--workers N]
DIR holds <run>/<cond>.npz dense prediction maps for all models (scripts/collect.py --dense). Writes
majority_wrong.csv (per model, target and image) and prints the share per model over the natural targets.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.analysis.consensus import majority_wrong
from src.pipelines.common import parallel
from src.utils import config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    C = config.conditions()
    runs = a.runs or config.model_runs()
    out = Path(a.out) if a.out else config.Paths.from_env().outputs / "region_consensus"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat(parallel(majority_wrong, [(a.dense, runs, c, C["num_classes"]) for c in C["natural"]], a.workers))
    df.to_csv(out / "majority_wrong.csv", index=False)
    g = df.groupby("run")[["majority_wrong", "wrong_segments"]].sum()
    g["share"] = g.majority_wrong / g.wrong_segments
    print(g.sort_values("share").round(3).to_string())
    print(f"share of wrong regions that are majority errors: {g.share.min():.1%} to {g.share.max():.1%}")


if __name__ == "__main__":
    main()
