"""Robustness of the wrong-region share (Figure 6) under other segment definitions (smaller and larger minimum
segment sizes, and wholly wrong ground-truth regions instead of predicted ones). Reads the dense prediction maps
(python -m scripts.collect --dense DIR; <DIR>/<run>/<cond>.npz with pred and gt) and writes one row per image.

    python -m scripts.region_sensitivity --dense DIR [--workers N] [--out DIR]
Summarise with the matched comparison of Figure 6 (src.analysis.regions.matched_w, column w_in<size> or w_gt).
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.regions import image_region_sizes
from src.data.pixels import K


def one(dense, run, cond):
    z = np.load(f"{dense}/{run}/{cond}.npz")
    model = run.replace("_cityscapes_pretrained", "").replace("_cityscapes", "_moe")
    return [dict(model=model, cond=cond, img=i, **image_region_sizes(p, g, K)) for i, (p, g) in
            enumerate(zip(z["pred"], z["gt"]))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("outputs/region_sensitivity"))
    a = ap.parse_args()
    jobs = [(a.dense, r, f[:-4]) for r in sorted(os.listdir(a.dense)) if not r.endswith("_dense")
            for f in sorted(os.listdir(f"{a.dense}/{r}")) if f.endswith(".npz")]
    with Pool(a.workers) as p:
        rows = [r for part in p.starmap(one, jobs) for r in part]
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).assign(err=lambda d: d.n_wrong / d.n_lab.clip(lower=1))
    df.to_csv(a.out / "regions_sizes.csv.gz", index=False)
    print(f"wrote {a.out / 'regions_sizes.csv.gz'} ({len(df)} images)")


if __name__ == "__main__":
    main()
