"""Write every paper figure as a PDF (default folder: outputs/figures).

Reads the outputs of the section 4-6 scripts.

    python -m scripts.make_figures [--ours outputs] [--out outputs/figures]
"""
import argparse
from pathlib import Path

import pandas as pd

from src.plotting import figures as F
from src.plotting import style
from src.utils import config

NAT = F.NATURAL


def per_model(df):
    nat = df[df.cond.isin(NAT)]
    return nat.groupby(["run", "method", "m", "cond"])[["mean_under", "set_size"]].mean() \
        .groupby(["run", "method", "m"]).mean().reset_index()


def inputs(a):
    O = a.ours
    return dict(cov=pd.read_csv(O / "measure_coverage/class_coverage.csv"),
                matched=pd.read_csv(O / "measure_coverage/matched_coverage.csv"),
                decomp=pd.read_csv(O / "explain_shift/decomposition.csv"),
                conf=pd.read_csv(O / "explain_shift/confusion_changes.csv"),
                regions=(pd.read_csv(O / "explain_shift/regions_per_image.csv")
                         if (O / "explain_shift/regions_per_image.csv").exists() else None),
                repair=pd.read_csv(O / "repair/repair_pixel.csv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ours", type=Path, default=Path("outputs"))
    ap.add_argument("--out", type=Path, default=Path("outputs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style.apply()
    d = inputs(a)
    names = {m["run"]: m["name"] for m in config.models()}
    save = lambda fig, name: (fig.savefig(a.out / f"{name}.pdf"), print("wrote", a.out / f"{name}.pdf"))
    pm = per_model(d["repair"])
    save(F.teaser(d["cov"], pm, names), "fig1_teaser")
    fig, t = F.matched_gap(d["matched"], names)
    save(fig, "fig2_matched_gap")
    t.to_csv(a.out / "fig2_matched_gap.csv", index=False)
    save(F.decomposition(d["decomp"]), "fig3_decomposition")
    save(F.confusion_map(d["conf"]), "fig4_confusion_map")
    if d["regions"] is not None:
        fig, w = F.wrong_regions(d["regions"])
        save(fig, "fig5_wrong_regions")
        w.to_csv(a.out / "fig5_wrong_regions.csv", index=False)
        print(w.groupby("pair")[["a", "b"]].mean().round(3))
    save(F.repair_budget(pm), "fig6_repair_budget")
    if (a.ours / "measure_coverage/validity_class.csv").exists():
        vc = pd.read_csv(a.ours / "measure_coverage/validity_class.csv")
        vs = pd.read_csv(a.ours / "measure_coverage/validity_split.csv")
        save(F.validity(vc, vs), "fig8_validity")
    pm.groupby(["method", "m"])[["mean_under", "set_size"]].mean().round(2).to_csv(a.out / "fig6_repair_budget.csv")


if __name__ == "__main__":
    main()
