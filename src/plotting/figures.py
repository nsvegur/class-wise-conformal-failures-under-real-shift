"""One function per paper figure. Each takes tidy data frames (the pipelines' CSVs) and returns a Figure."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import style as S

NATURAL = ["acdc_fog", "acdc_night", "acdc_rain", "acdc_snow", "bdd_val", "mapillary_val", "idd_val"]
SYN = ["cityscapes_c_brightness", "cityscapes_c_contrast", "cityscapes_c_defocus_blur", "cityscapes_c_fog",
       "cityscapes_c_jpeg_compression"]
LABEL = {"acdc_fog": "ACDC fog", "acdc_night": "ACDC night", "acdc_rain": "ACDC rain", "acdc_snow": "ACDC snow",
         "bdd_val": "BDD100K", "mapillary_val": "Mapillary", "idd_val": "IDD", "syn_pooled": "Cityscapes-C",
         "cs_ref_val": "Cityscapes (other cities)", "cityscapes_c_brightness": "CS-C brightness",
         "cityscapes_c_contrast": "CS-C contrast", "cityscapes_c_defocus_blur": "CS-C defocus",
         "cityscapes_c_fog": "CS-C fog", "cityscapes_c_jpeg_compression": "CS-C JPEG"}
CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
           "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]


def strong(df, col="run"):
    return df[df[col].str.endswith("_pretrained")]


# ---------------------------------------------------------------- fig1_teaser.pdf
def _per_class_panel(ax, cov, min_px, target):
    d = strong(cov)
    d = d[d.px >= min_px].assign(cov=lambda x: 100 * x["cov"])
    m = d.groupby(["target", "cls"])["cov"].mean().unstack("target")
    nat = m[[c for c in NATURAL if c in m]]
    order = nat.mean(1).sort_values().index
    y = np.arange(len(order))
    ax.hlines(y, nat.loc[order].mean(1), m.loc[order, "syn_pooled"], color=S.GRID, lw=2.2, zorder=1)
    ax.scatter(nat.loc[order].mean(1), y, s=26, color=S.NATURAL, zorder=4, edgecolor="white", lw=0.6,
               label="real shift (mean over 7 test sets)")
    ax.scatter(m.loc[order, "syn_pooled"], y, s=26, marker="D", color=S.SYNTHETIC, zorder=3, edgecolor="white", lw=0.6,
               label="synthetic corruptions (Cityscapes-C)")
    ax.scatter(m.loc[order, "cs_ref_val"], y, s=20, marker="s", color=S.CLEAN, zorder=3, edgecolor="white", lw=0.6,
               label="no shift (other Cityscapes images)")
    ax.axvline(target, color=S.INK, lw=0.8, ls="--", zorder=1)
    ax.set_yticks(y, [CLASSES[k] for k in order])
    ax.set_xlabel("class-wise coverage (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)


def per_class_coverage(cov: pd.DataFrame, min_px=200, target=90):
    """Dot plot: per-class coverage of clean-calibrated class-wise thresholds (mean over public models)."""
    fig, ax = plt.subplots(figsize=(S.FULL, 3.3))
    _per_class_panel(ax, cov, min_px, target)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.2)
    return fig


def teaser(cov: pd.DataFrame, repair_pm: pd.DataFrame, names: dict, min_px=200, target=90, m=20):
    """Teaser figure. (a) Per-class coverage of clean-calibrated thresholds under real shift, synthetic corruption and no
    shift. (b) Per model, the coverage shortfall under real shift before and after the repair with m labelled images."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL, 3.4), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.55))
    _per_class_panel(a, cov, min_px, target)
    a.set_title("(a) clean-calibrated thresholds, per class", loc="left")
    p = repair_pm[(repair_pm.m == m) & repair_pm.method.isin(["src", "repair_cv", "oracle"])]
    t = p.pivot_table(index="run", columns="method", values="mean_under").sort_values("src")
    y = np.arange(len(t))
    b.hlines(y, t.repair_cv, t.src, color=S.GRID, lw=2.2, zorder=1)
    b.scatter(t.src, y, s=26, color=S.NATURAL, zorder=3, edgecolor="white", lw=0.6)
    b.scatter(t.repair_cv, y, s=26, marker="D", color=S.REPAIR, zorder=4, edgecolor="white", lw=0.6,
              label=f"real shift after the repair ({m} labelled target images)")
    b.set_yticks(y, [names.get(r, r) for r in t.index])
    b.set_xlabel("coverage shortfall under real shift\n(points below 90%, mean over classes)")
    b.set_xlim(left=0)
    b.grid(axis="y", visible=False)
    b.set_title("(b) shortfall per model", loc="left")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, handletextpad=0.3,
               columnspacing=1.2)
    return fig


# ---------------------------------------------------------------- fig2_matched_gap.pdf
def matched_gap(draws: pd.DataFrame, names: dict, min_img=20, pool="syn"):
    """Forest plot: per model, matched natural minus synthetic class-wise coverage loss with a 95% draw interval."""
    d = draws[draws["pool"] == pool]
    rows = []
    for run, g in d.groupby("run"):
        keep = g.groupby("cond").n_img.mean()
        keep = keep[keep >= min_img].index
        by = g[g.cond.isin(keep)].groupby("draw").gap.mean()
        lo, hi = np.nanpercentile(by, [2.5, 97.5])
        rows.append(dict(run=run, gap=by.mean(), lo=lo, hi=hi, moe=not run.endswith("_pretrained")))
    t = pd.DataFrame(rows).sort_values(["moe", "gap"])
    fig, ax = plt.subplots(figsize=(S.HALF, 3.0))
    y = np.arange(len(t))
    col = np.where(t.moe, S.VIOLET, S.NATURAL)
    ax.hlines(y, t.lo, t.hi, color=col, lw=1.4)
    ax.scatter(t.gap, y, color=col, s=22, zorder=3, edgecolor="white", lw=0.6)
    ax.axvline(0, color=S.INK, lw=0.8)
    ax.axhline((~t.moe).sum() - 0.5, color=S.MUTED, lw=0.6, ls=":")
    ax.set_yticks(y, [names.get(r, r) for r in t.run])
    ax.set_xlabel("extra class-wise coverage loss, real − synthetic\nat matched per-image error rate (points)")
    ax.grid(axis="y", visible=False)
    return fig, t


# ---------------------------------------------------------------- fig3_decomposition.pdf
def decomposition(reg: pd.DataFrame):
    """Horizontal stacked bars: error increase split into class-mix and confusion parts (mean over models)."""
    conds = NATURAL + SYN + ["cs_ref_val"]
    m = reg.groupby("cond")[["mix_part", "conf_part"]].mean().reindex(conds).dropna() * 100
    fig, ax = plt.subplots(figsize=(S.HALF, 3.0))
    y = np.arange(len(m))[::-1]
    ax.barh(y, m.mix_part, color=S.YELLOW, height=0.66, label="class-mix change", edgecolor="white", lw=0.5)
    ax.barh(y, m.conf_part, left=m.mix_part.clip(lower=0), color=S.NATURAL, height=0.66, label="confusion change",
            edgecolor="white", lw=0.5)
    ax.set_yticks(y, [LABEL.get(c, c) for c in m.index])
    ax.axvline(0, color=S.INK, lw=0.8)
    ax.set_xlabel("pixel error increase over clean (points)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return fig


# ---------------------------------------------------------------- fig4_confusion_map.pdf
def confusion_map(cc: pd.DataFrame, top=12):
    """Heatmap: the confusion increases P_t(pred|true) - P_s(pred|true) that grow most (mean over strong models)."""
    d = strong(cc)
    cols = NATURAL + ["syn_pooled"]
    m = d[d.cond.isin(cols)].groupby(["true", "pred", "cond"]).delta.mean().unstack("cond")[cols] * 100
    m = m.loc[m[NATURAL].max(1).sort_values(ascending=False).index[:top]]
    fig, ax = plt.subplots(figsize=(S.FULL, 2.9))
    vmax = float(np.nanmax(m.values))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 0.5 else "·", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.55 * vmax else S.INK2)
    ax.set_xticks(range(len(cols)), [LABEL[c] for c in cols])
    ax.set_yticks(range(m.shape[0]), [f"{t} → {p}" for t, p in m.index])
    ax.axvline(len(NATURAL) - 0.5, color="white", lw=3)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("increase of P(pred | true), points", fontsize=7)
    cb.outline.set_visible(False)
    return fig


# ---------------------------------------------------------------- fig5_wrong_regions.pdf
CS_C_ALL = ["cityscapes_c_" + c for c in ["brightness", "contrast", "defocus_blur", "fog", "gaussian_noise",
                                           "jpeg_compression", "shot_noise"]]
REGION_PAIRS = [  # (panel title, natural side label, comparison label, side a conds, side b conds)
    ("new scenes vs\nCityscapes-C", "real", "Cityscapes-C", NATURAL, CS_C_ALL),
    ("new scenes vs\nFoggy Cityscapes", "real", "Foggy CS", NATURAL,
     ["foggy_cs_beta0.005", "foggy_cs_beta0.01", "foggy_cs_beta0.02"]),
    ("IDD vs IDD-C\n(same scenes)", "IDD", "IDD-C", ["idd_val"], [c.replace("cityscapes_c_", "idd_c_") for c in CS_C_ALL]),
]


def wrong_regions(per_image: pd.DataFrame):
    """Matched share of wrong pixels in wholly wrong regions: per model (grey lines) and mean (coloured), three pairs."""
    from ..analysis.regions import matched_w
    fig, axs = plt.subplots(1, 3, figsize=(S.FULL, 2.2), sharey=True)
    rows = []
    for ax, (title, la, lb, A, B) in zip(axs, REGION_PAIRS):
        vals = []
        for m, t in per_image.groupby("model"):
            wa, wb, nb = matched_w(t, t.cond.isin(A).values, t.cond.isin(B).values)
            if np.isfinite(wa):
                vals.append((wa, wb)); rows.append(dict(pair=title.replace("\n", " "), model=m, a=wa, b=wb, bins=nb))
        v = np.array(vals)
        for wa, wb in v:
            ax.plot([0, 1], [wa, wb], color=S.MUTED, lw=0.6, alpha=0.6)
        cb = S.NATURAL if lb == "IDD-C" else S.SYNTHETIC
        ax.plot([0, 1], v.mean(0), color=S.INK, lw=1.6, zorder=3)
        ax.scatter([0, 1], v.mean(0), color=[S.NATURAL, cb], s=36, zorder=4, edgecolor="white", lw=0.6)
        ax.set_xticks([0, 1], [la, lb])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(title, fontsize=8)
        ax.text(0.5, 0.03, f"{(v[:, 0] > v[:, 1]).sum()} of {len(v)} models higher on the left",
                transform=ax.transAxes, ha="center", fontsize=6.5, color=S.INK2)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("matched share of wrong pixels\nin wholly wrong regions")
    axs[0].set_ylim(0, 1)
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


# ---------------------------------------------------------------- fig6_repair_budget.pdf
METHOD_STYLE = {  # name in the data -> (label, colour, marker, linestyle)
    "src": ("clean calibration", S.CLEAN, "s", ":"),
    "prior_only": ("other real domains, no labels", S.YELLOW, "v", "--"),
    "tgt": ("target labels only", S.SYNTHETIC, "o", "-"),
    "han_pac": ("labelled audit (Han et al.)", S.MAGENTA, "^", "-"),
    "repair_cv": ("repair (ours)", S.REPAIR, "D", "-"),
    "oracle": ("oracle", S.INK, "", "--"),
}


def repair_budget(per_model: pd.DataFrame, budgets=(5, 10, 20, 50)):
    """Two panels vs labelled target images: mean coverage shortfall and mean set size (means over models)."""
    fig, axs = plt.subplots(1, 2, figsize=(S.FULL, 2.4))
    for meth, (lab, col, mk, ls) in METHOD_STYLE.items():
        g = per_model[per_model.method == meth].groupby("m")[["mean_under", "set_size"]].mean().reindex(budgets)
        if g.isna().all().all():
            continue
        for ax, v in zip(axs, ["mean_under", "set_size"]):
            if meth == "oracle" and v == "mean_under":
                continue
            ax.plot(g.index, g[v], color=col, marker=mk or None, ls=ls, label=lab, ms=4)
    axs[0].set_ylabel("coverage shortfall\n(points below 90%)")
    axs[1].set_ylabel("mean prediction-set size")
    axs[1].set_yscale("log")
    axs[1].set_yticks([1, 2, 3, 5, 10, 19], ["1", "2", "3", "5", "10", "19"])
    axs[1].minorticks_off()
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.minorticks_off()
        ax.set_xlabel("labelled target images")
    axs[0].set_ylim(bottom=0)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- fig8_validity.pdf (appendix: no-shift check)
def validity(cls: pd.DataFrame, split: pd.DataFrame, target=90, min_share=0.5):
    """(a) Per class, pixel-level coverage of clean class-wise thresholds over random image splits of the clean
    Cityscapes images (mean and 5-95% range, mean over the public models), and the paper's fixed split (calibration
    images against other cities). (b) Coverage shortfall per split, pixel and image level, all 14 models; ticks: the
    fixed split of each model."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL, 3.1), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.45))
    d = strong(cls)
    d = d[(d.level == "pix") & (d.share_scored >= min_share)]
    m = d.groupby("cls")[["mean", "p05", "p95", "fixed"]].mean()
    m = m[d.groupby("cls").size().reindex(m.index) == d.run.nunique()].sort_values("mean")
    y = np.arange(len(m))
    a.hlines(y, m.p05, m.p95, color=S.GRID, lw=4, zorder=1, label="random splits, 5–95%")
    a.scatter(m["mean"], y, s=22, color=S.CLEAN, zorder=3, edgecolor="white", lw=0.6, label="random splits, mean")
    a.scatter(m.fixed, y, s=20, marker="s", color=S.NATURAL, zorder=4, edgecolor="white", lw=0.6,
              label="fixed split (other cities)")
    a.axvline(target, color=S.INK, lw=0.8, ls="--", zorder=0)
    a.set_yticks(y, [CLASSES[k] for k in m.index])
    a.set_xlabel("class-wise coverage, pixel level (%)")
    a.grid(axis="y", visible=False)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0)
    r = split[split.split >= 0]
    bins = np.linspace(0, max(5.0, r.pix_short.quantile(0.995)), 41)
    for col, lab, c in (("pix_short", "pixel level", S.CLEAN), ("img_short", "image level", S.REPAIR)):
        b.hist(r[col], bins=bins, color=c, alpha=0.6, label=lab, density=True)
        f = split[split.split == -1][col]
        b.plot(f, np.full(len(f), -0.03), "|", color=c, ms=8, mew=1.2, transform=b.get_xaxis_transform(),
               clip_on=False)
    b.set_xlabel("coverage shortfall per split (points)")
    b.set_ylabel("density")
    b.set_yticks([])
    b.legend(loc="upper right")
    a.set_title("(a) per-class coverage", loc="left", pad=34)
    b.set_title("(b) shortfall per split", loc="left", pad=34)
    return fig
