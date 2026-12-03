"""Appendix "The cause: further results" (class-level share of error by scene and corruption, the class mix oracle on
IDD, transfer of a clean error model, errors shared between models).

    python -m scripts.error_structure [--signals DIR ...] [--runs RUN ...] [--out DIR] [--only NAME ...]
Writes scene_eta2.csv, class_mix_oracle.csv, error_model_transfer.csv, crossfit_transfer.csv, error_overlap.csv and
prints the numbers the appendix reports (public models).
"""
from __future__ import annotations

import pandas as pd

from src.pipelines.common import parallel, run_name
from src.pipelines.error_structure import (class_mix_oracle, crossfit_transfer, error_model_transfer, error_overlap,
                                           scene_eta2)
from src.utils import cli, config

PER_RUN = {"scene_eta2": scene_eta2, "class_mix_oracle": class_mix_oracle, "error_model_transfer": error_model_transfer,
           "crossfit_transfer": crossfit_transfer}


def summary(out, strong):
    pd.set_option("display.width", 200)
    f = lambda name: out / f"{name}.csv"
    if f("scene_eta2").exists():
        d = pd.read_csv(f("scene_eta2"))
        d = d[d.run.isin(strong)]
        cell = d.groupby(["run", "cell"]).eta2.mean().groupby("cell").mean()
        print("eta^2 per cell (mean over conditions, then public models):", cell.round(3).to_dict())
        print("Foggy Cityscapes per fog density:", d[d.cell == "foggy"].groupby("cond").eta2.mean().round(3).to_dict())
    if f("class_mix_oracle").exists():
        d = pd.read_csv(f("class_mix_oracle"))
        d = d[d.run.isin(strong) & (d.est == "cv") & (d.cond == "idd_val")]
        print(f"IDD, recovered share (median over {len(d)} public models): clean profile {d.rec_nat_src.median():.3f} -> "
              f"true class mix {d.rec_nat_cor.median():.3f}; higher in {(d.rec_nat_cor > d.rec_nat_src).sum()}/{len(d)}")
    if f("error_model_transfer").exists():
        d = pd.read_csv(f("error_model_transfer"))
        d = d[d.run.isin(strong) & (d.side == "pair")]
        for s, g in d.groupby("signal"):
            r = g.groupby("run")[["rec_nat", "rec_syn"]].mean()
            print(f"clean error model ({s}): recovered natural {r.rec_nat.mean():.3f} vs synthetic {r.rec_syn.mean():.3f}; "
                  f"natural lower in {(r.rec_nat < r.rec_syn).sum()}/{len(r)}")
    if f("crossfit_transfer").exists():
        d = pd.read_csv(f("crossfit_transfer"))
        d = d[d.run.isin(strong) & (d.side == "pair")]
        for s in ("none", "msp"):
            print(f"cross-fitted ({s}): natural {d[f'{s}_nat_rec_cv'].mean():.3f} vs synthetic {d[f'{s}_syn_rec_cv'].mean():.3f}")
    if f("error_overlap").exists():
        d = pd.read_csv(f("error_overlap"))
        nat = d[d.cond.isin(config.conditions()["natural"])].groupby("cond")[["shared", "same_class", "kappa"]].mean()
        print("errors shared by a pair of models (mean over pairs), natural targets:\n", nat.round(3).to_string())


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--only", nargs="*", default=None, help=f"subset of {list(PER_RUN) + ['error_overlap']}")
    a = ap.parse_args()
    runs, out = cli.resolve(a, "error_structure")
    want = a.only or list(PER_RUN) + ["error_overlap"]
    for name, fn in PER_RUN.items():
        if name in want:
            cli.save(parallel(fn, [(r,) for r in runs], a.workers), out, name)
    if "error_overlap" in want:
        C = config.conditions()
        conds = [C["source"], C["no_shift_control"]] + C["natural"] + C["synthetic"] + C["noise"]
        df = error_overlap(runs, conds)
        df.to_csv(out / "error_overlap.csv", index=False)
        print(f"wrote {out / 'error_overlap.csv'} ({len(df)} rows)")
    summary(out, [run_name(r) for r in runs if run_name(r) in config.model_runs("strong")])


if __name__ == "__main__":
    main()
