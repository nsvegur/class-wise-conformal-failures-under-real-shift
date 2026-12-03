"""Appendix: the prior ablation at equal set size. A real prior also gives larger sets, and larger sets cover more, so
the clean and synthetic priors are given a stricter level until their mean set size matches the real prior's, at the
same weight. Shortfall is always measured against 90%. 20 labelled target images, 50 draws (the same draws for every
prior), weights 25, 100 and 400.

    python -m scripts.prior_equal_size [--signals DIR ...] [--runs RUN ...] [--out DIR]
Writes prior_equal_size.csv (one row per model, test set, draw, prior, weight and level) and prints the summary.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from src.conformal.class_conditional import SortedPrior
from src.data.pixels import K, load_pixels
from src.evaluation.coverage import class_coverage, summarise
from src.pipelines.common import parallel, run_name
from src.utils import cli, config

BUDGET, DRAWS, WEIGHTS = 20, 50, (25, 100, 400)
LEVELS = (0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01)


def one_run(run_dir, alpha: float, min_px: int) -> list[dict]:
    run, C = run_name(run_dir), config.conditions()
    src = load_pixels(run_dir, C["source"])
    data = {c: load_pixels(run_dir, c) for c in C["synthetic"] + C["natural"]}
    sp = lambda ps: SortedPrior(np.concatenate([p.s for p in ps]), np.concatenate([p.gt for p in ps]), K)
    priors = {"clean": sp([src]), "synthetic": sp([src] + [data[c] for c in C["synthetic"] if data[c] is not None])}
    rng = np.random.default_rng(zlib.crc32(f"prior_equal_size/{run}".encode()))
    rows = []
    for cond in C["natural"]:
        x = data[cond]
        if x is None:
            continue
        priors["real"] = sp([src] + [data[c] for c in C["natural"] if c != cond and data[c] is not None])
        for d in range(DRAWS):
            lm = np.isin(x.img, rng.choice(x.n_images, BUDGET, replace=False))
            tm = ~lm
            for name, prior in priors.items():
                for w in WEIGHTS:
                    for a in ((alpha,) if name == "real" else LEVELS):
                        q = prior.thresholds(x.s[lm], x.gt[lm], w, a)
                        cc = class_coverage(x.gt[tm], x.s[tm], np.where(np.isnan(q), np.inf, q), 1 - x.p[tm])
                        s = summarise(cc, alpha, min_px)
                        rows.append(dict(run=run, cond=cond, draw=d, prior=name, weight=w, level=a,
                                         shortfall=s["mean_under"], set_size=s["set_size"]))
    return rows


def equal_size_summary(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Per model, test set and weight: the real prior's shortfall and set size, and each other prior's shortfall at
    the level giving the same set size (linear interpolation in set size; nan when no level reaches it)."""
    cur = df.groupby(["run", "cond", "prior", "weight", "level"])[["shortfall", "set_size"]].mean().reset_index()
    out = []
    for (run, cond, w), g in cur.groupby(["run", "cond", "weight"]):
        real = g[g.prior == "real"].iloc[0]
        r = dict(run=run, cond=cond, weight=w, real=real["shortfall"], real_size=real["set_size"])
        for k in ("clean", "synthetic"):
            h = g[g.prior == k].sort_values("set_size")
            fixed = h[h.level == alpha].iloc[0]
            r[f"{k}_fixed"], r[f"{k}_fixed_size"] = fixed["shortfall"], fixed["set_size"]
            ok = h["set_size"].min() <= real["set_size"] <= h["set_size"].max()
            r[f"{k}_equal"] = np.interp(real["set_size"], h["set_size"], h["shortfall"]) if ok else np.nan
        out.append(r)
    return pd.DataFrame(out)


def main():
    a = cli.parser(__doc__).parse_args()
    P = config.paper()
    runs, out = cli.resolve(a, "prior_equal_size")
    df = cli.save(parallel(one_run, [(r, P["alpha"], P["min_pixels_per_class"]) for r in runs], a.workers), out,
                  "prior_equal_size")
    s = equal_size_summary(df, P["alpha"])
    s.to_csv(out / "prior_equal_size_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.groupby("weight").mean(numeric_only=True).round(2).to_string())
    for k in ("clean", "synthetic"):
        for w, g in s.groupby("weight"):
            v = g[g[f"{k}_equal"].notna()]
            print(f"{k} w={w}: fixed-level ratio {g[f'{k}_fixed'].mean() / g.real.mean():.2f}, equal-size ratio "
                  f"{v[f'{k}_equal'].mean() / v.real.mean():.2f}, real lower in {(v.real < v[f'{k}_equal']).sum()} of "
                  f"{len(v)} model-test-set pairs ({len(g) - len(v)} pairs never reach the size)")


if __name__ == "__main__":
    main()
