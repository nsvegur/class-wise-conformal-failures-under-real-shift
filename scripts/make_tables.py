r"""Write the paper's LaTeX tables from this repository's outputs (default folder: outputs/tables).

    python -m scripts.make_tables [--ours outputs] [--out outputs/tables]

Unless a table says otherwise, every number is a mean over models of the mean over the seven real conditions of the
mean over label draws, at 20 labelled target images, pixel level, 90% target. "Shortfall" is the mean over classes of
max(0, 90 - coverage) in percentage points; "CovGap" is the two-sided mean |coverage - 90| of Ding et al. (2023).
The second-source table reads <ours>/second_source/, written by
    CCU_CONFIG_DIR=configs/second_source python -m scripts.generality --signals <dir> --runs <runs> \
        --out outputs/second_source
"""
import argparse
from pathlib import Path

import pandas as pd

from src.utils import config

NAT = ["acdc_fog", "acdc_night", "acdc_rain", "acdc_snow", "bdd_val", "mapillary_val", "idd_val"]
NAMES = {m["run"]: m["name"] for m in config.models()}


def per_model(df, cols, by=("method",)):
    nat = df[df.cond.isin(NAT)]
    return nat.groupby(["run", *by, "cond"])[list(cols)].mean().groupby(["run", *by]).mean()


def _fmt(v, nd=1):
    return "--" if v is None or pd.isna(v) else f"{v:.{nd}f}"


MAIN = [  # group, label, source, method
    ("Simplest baselines", "Clean calibration (no adaptation)", "rep", "src"),
    ("Simplest baselines", "Target labels only", "rep", "tgt"),
    ("Simplest baselines", "Other real domains only (no labels)", "rep", "prior_only"),
    ("Simplest baselines", "All real data pooled with equal weight", "rep", "pool_equal"),
    ("Simplest baselines", "Temperature scaling, then clean calibration", "rep", "temp"),
    ("Simplest baselines", "One threshold for all classes, on target labels", "rep", "marginal_tgt"),
    ("Existing methods", "Clustered conformal \\citep{ding2023class}", "rep", "clustered"),
    ("Existing methods", "Multi-environment resizing \\citep{duchi2025predictive}", "rep", "resized"),
    ("Existing methods", "Union over domains \\citep{yang2026multi}", "rep", "union"),
    ("Existing methods", "Weighted conformal on other real domains \\citep{tibshirani2019conformal}", "wcp", "wcp_prior_pixel"),
    ("Existing methods", "Synthetic-powered inference \\citep{bashari2026synthetic}", "spi", "spi"),
    ("Existing methods", "Labelled audit \\citep{han2026label}", "rep", "han_pac"),
    ("Ours", "\\textbf{Repair}: other real domains + target labels", "rep", "repair_cv"),
    ("Reference", "Oracle (calibrated on the test pixels)", "rep", "oracle"),
]

FULL_EXTRA = [
    ("No target labels", "APS score, clean calibration", "rep", "aps_src"),
    ("No target labels", "Randomised APS, clean calibration", "raps", "aps_rand_src"),
    ("No target labels", "RAPS, clean calibration", "raps", "raps_src"),
    ("No target labels", "Weighted conformal, clean calibration", "wcp", "wcp_src_pixel"),
    ("No target labels", "Weighted conformal, other real domains, image context", "wcp", "wcp_prior_context"),
    ("20 labelled target images", "Per-class temperature scaling", "rep", "ctemp"),
    ("20 labelled target images", "Target labels only, full set when too few \\citep{han2026label}", "rep", "tgt_inf"),
    ("Prior ablations (weight 25)", "Clean Cityscapes prior + labels", "rep", "clean_25"),
    ("Prior ablations (weight 25)", "Clean + synthetic corruptions prior + labels", "rep", "syn_25"),
    ("Prior ablations (weight 25)", "Real prior, target's whole dataset left out", "rep", "natds_25"),
    ("Prior ablations (weight 25)", "Real prior + labels", "rep", "repair_25"),
    ("Weight choice", "Repair, one weight per class", "rep", "repair_cv_cls"),
]

IMG = {"src": "src_crc", "tgt": "tgt_crc", "repair_cv": "repair_crc_20", "oracle": "oracle_crc"}


def _summ(frames, src, meth):
    d = frames[src]
    d = d[d.method == meth]
    if d.empty:
        return {}
    cols = [c for c in ("mean_under", "set_size", "lose_gt10", "mean_abs_dev") if c in d]
    pm = per_model(d, cols)
    return {c: pm[c].mean() for c in cols}


def table_repair(O: Path, out: Path):
    rep = pd.read_csv(O / "repair/repair_pixel.csv")
    frames = {"rep": rep[rep.m == 20], "raps": pd.read_csv(O / "repair_baselines/raps_draws.csv"),
              "spi": pd.read_csv(O / "repair_baselines/spi_draws.csv").rename(columns={"short": "mean_under"}),
              "wcp": pd.read_csv(O / "weighted_conformal/weighted_conformal.csv")}
    img = pd.read_csv(O / "repair/repair_image.csv")
    img = per_model(img[img.m == 20], ("img_short", "set_size")).groupby("method").mean()
    rows = []
    for spec in MAIN + FULL_EXTRA:
        group, label, src, meth = spec
        s = _summ(frames, src, meth)
        if not s:
            print(f"  missing method {meth}: rerun scripts.repair")
        im = img.loc[IMG[meth]] if meth in IMG and IMG[meth] in img.index else None
        rows.append(dict(group=group, label=label, method=meth, short=s.get("mean_under"), lose=s.get("lose_gt10"),
                         size=s.get("set_size"), covgap=s.get("mean_abs_dev"),
                         img_short=None if im is None else im.img_short, img_size=None if im is None else im.set_size,
                         main=spec in MAIN))
    t = pd.DataFrame(rows)
    t.drop(columns="main").to_csv(out / "tab_repair.csv", index=False)

    def write(sub, name, full):
        ncol = 6 if full else 7
        L = ["\\begin{tabular}{ll" + "r" * (ncol - 2) + "}", "\\toprule"]
        if full:
            L.append(" & Method & Shortfall & Classes $>$10 below & Set size & CovGap \\\\")
        else:
            L += [" & & \\multicolumn{3}{c}{Pixel level} & \\multicolumn{2}{c}{Image level} \\\\",
                  "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
                  " & Method & Shortfall & Classes $>$10 below & Set size & Shortfall & Set size \\\\"]
        L.append("\\midrule")
        for g, gg in sub.groupby("group", sort=False, observed=True):
            L.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{g}}}}} \\\\")
            for _, r in gg.iterrows():
                cells = [_fmt(r.short), _fmt(r.lose), _fmt(r["size"], 2)]
                cells += [_fmt(r.covgap)] if full else [_fmt(r.img_short), _fmt(r.img_size, 2)]
                L.append(f" & {r.label} & " + " & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (out / name).write_text("\n".join(L))

    write(t[t.main], "tab_repair_main.tex", full=False)
    order = ["Simplest baselines", "No target labels", "Existing methods", "20 labelled target images",
             "Prior ablations (weight 25)", "Weight choice", "Ours", "Reference"]
    full = t.assign(group=pd.Categorical(t.group, order, ordered=True)).sort_values("group", kind="stable")
    write(full, "tab_repair_full.tex", full=True)
    return t


def table_image_level(O: Path, out: Path):
    d = pd.read_csv(O / "repair/repair_image.csv")
    t = per_model(d, ("img_short", "set_size"), by=("method", "m")).groupby(["method", "m"]).mean()
    t.round(2).to_csv(out / "tab_image_level.csv")
    names = {"src_crc": "Clean calibration", "tgt_crc": "Target labels only", "repair_crc_20": "Repair",
             "oracle_crc": "Oracle"}
    ms = [5, 10, 20, 50]  # 100 exists only for the 600-image conditions
    L = ["\\begin{tabular}{l" + "r" * len(ms) + "}", "\\toprule",
         "Labelled images & " + " & ".join(map(str, ms)) + " \\\\", "\\midrule"]
    for meth, lab in names.items():
        cells = [f"{t.loc[(meth, m)].img_short:.1f} / {t.loc[(meth, m)].set_size:.2f}" if (meth, m) in t.index else "--"
                 for m in ms]
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_image_level.tex").write_text("\n".join(L))


def table_per_model(O: Path, out: Path):
    rep = pd.read_csv(O / "repair/repair_pixel.csv")
    rep = rep[rep.m == 20]
    pm = per_model(rep[rep.method.isin(["src", "tgt", "repair_cv", "oracle"])], ("mean_under", "set_size")).unstack("method")
    ref = rep[(rep.cond == config.conditions()["no_shift_control"]) & (rep.method == "repair_cv")].groupby("run").mean_under.mean()
    order = [m["run"] for m in config.models() if m["run"] in pm.index]
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{Shortfall, real shift} & \\multicolumn{2}{c}{Set size} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
         "Model & Clean & Target only & Repair & Repair, no shift & Repair & Oracle \\\\", "\\midrule"]
    for r in order:
        u, s = pm.loc[r, "mean_under"], pm.loc[r, "set_size"]
        L.append(f"{NAMES[r]} & {u['src']:.1f} & {u['tgt']:.1f} & {u['repair_cv']:.1f} & {ref[r]:.1f} & "
                 f"{s['repair_cv']:.2f} & {s['oracle']:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_per_model.tex").write_text("\n".join(L))


def table_models(out: Path):
    arch = {"cnn": "CNN", "transformer": "Transformer", "mask": "Mask classification", "moe": "Sparse MoE"}
    src = lambda s: (s.replace("mmsegmentation", "MMSegmentation").replace("huggingface", "Hugging Face")
                     .replace("own", "trained by us").replace("rein", "Rein (official)"))
    L = ["\\begin{tabular}{lll}", "\\toprule", "Model & Architecture & Source \\\\", "\\midrule"]
    L += [f"{m['name']} & {arch[m['arch']]} & {src(m['source'])} \\\\" for m in config.models()]
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_models.tex").write_text("\n".join(L))


def table_eta2(O: Path, out: Path):
    d = pd.read_csv(O / "explain_shift/eta2_matched.csv")
    d = d[d.run.str.endswith("_pretrained")]
    g = d.groupby("cond").agg(gap=("gap", "mean"), kept=("kept", "mean")).sort_values("gap", ascending=False)
    lab = dict(zip(NAT, ["ACDC fog", "ACDC night", "ACDC rain", "ACDC snow", "BDD100K", "Mapillary", "IDD"]))
    L = ["\\begin{tabular}{lrr}", "\\toprule", "Condition & $\\eta^2$, real minus synthetic & Images matched \\\\",
         "\\midrule"]
    L += [f"{lab[c]} & ${r.gap:+.3f}$ & {r.kept:.2f} \\\\" for c, r in g.iterrows()]
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_eta2.tex").write_text("\n".join(L))
    g.round(3).to_csv(out / "tab_eta2.csv")


def table_protocol(O: Path, out: Path):
    """Cityscapes-protocol targets (ACDC) vs remapped-label targets, from scripts/annotation_protocol.py."""
    s = pd.read_csv(O / "annotation_protocol/protocol_summary.csv").set_index("protocol")
    lab = {"cityscapes": "ACDC (same protocol)", "remapped": "BDD, Mapillary, IDD (remapped)"}
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "Targets & Clean shortfall & Matched gap & Confusion share & Repair shortfall & Size (oracle) \\\\",
         "\\midrule"]
    for p, r in s.iterrows():
        L.append(f"{lab[p]} & {r.clean_short:.1f} & ${r.matched_gap:+.1f}$ & {r.confusion_share:.2f} & "
                 f"{r.repair_short:.1f} & {r.repair_size:.2f} ({r.oracle_size:.2f}) \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_protocol.tex").write_text("\n".join(L))


def table_second_source(O: Path, out: Path):
    """Models trained on Mapillary Vistas, from scripts/generality.py with configs/second_source (role names: the
    condition "mapillary_val" is Cityscapes there). Repair: cross-fitted prior weight, as in the main table."""
    rep = pd.read_csv(O / "second_source/repair_pixel.csv")
    mc = pd.read_csv(O / "second_source/matched_coverage.csv")
    mc = mc[mc["pool"] == "syn"]
    gap = mc.groupby(["run", "cond"])[["loss_nat", "loss_syn"]].mean().groupby("run").mean()
    pm = per_model(rep[rep.m == 20], ("mean_under",)).mean_under.unstack("method")
    sz = per_model(rep[rep.m == 20], ("set_size",)).set_size.unstack("method")
    dc = pd.read_csv(O / "second_source/decomposition.csv")
    share = dc[dc.kind == "natural"].groupby("run").conf_share.mean()  # mean over targets, as in the protocol table
    t = pd.DataFrame({"real": gap.loss_nat, "synthetic": gap.loss_syn, "confusion share": share, "clean": pm["src"],
                      "target only": pm["tgt"], "repair": pm["repair_cv"], "size": sz["repair_cv"],
                      "oracle size": sz["oracle"]})
    t.round(2).to_csv(out / "tab_second_source.csv")
    names = {"dlv3p_r50_mapillary_pretrained": "DeepLabV3+ R50", "m2f_swin_l_mapillary_pretrained": "Mask2Former Swin-L",
             "maskformer_r50_mapillary_pretrained": "MaskFormer R50"}
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Matched coverage loss} & & \\multicolumn{3}{c}{Shortfall, 20 labelled images} & \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){5-7}",
         "Model (Mapillary-trained) & Real & Synthetic & Confusion share & Clean & Target only & Repair & "
         "Size (oracle) \\\\", "\\midrule"]
    L += [f"{names.get(run, run)} & {r.real:.1f} & {r.synthetic:.1f} & {r['confusion share']:.2f} & {r.clean:.1f} & "
          f"{r['target only']:.1f} & {r.repair:.1f} & {r['size']:.2f} ({r['oracle size']:.2f}) \\\\" for run, r in t.iterrows()]
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_second_source.tex").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", type=Path, default=Path("outputs"))
    ap.add_argument("--out", type=Path, default=Path("outputs/tables"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    print(table_repair(a.ours, a.out).drop(columns=["group", "main"]).round(2).to_string())
    table_image_level(a.ours, a.out)
    table_per_model(a.ours, a.out)
    table_models(a.out)
    table_eta2(a.ours, a.out)
    table_protocol(a.ours, a.out)
    if (a.ours / "second_source/repair_pixel.csv").exists():
        table_second_source(a.ours, a.out)


if __name__ == "__main__":
    main()
