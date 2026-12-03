"""Appendix: how tight the coverage bound is on data (image and pixel level), and the label-budget share of section 6.

    python -m scripts.bound_check [--signals DIR ...] [--runs RUN ...] [--out DIR] [--only image pixel budget]
The paper's image-level check uses the 14 models; its second check uses the three dense mixture-of-experts models
(--runs bisenetv2_cityscapes_dense ddrnet_cityscapes_dense segformer_cityscapes_dense) at both levels.
Writes bound_img.csv, bound_pixel.csv, budget.csv and prints the summaries.
"""
from __future__ import annotations

import pandas as pd

from src.pipelines.bound_check import budget_binding, image_bound, pixel_bound
from src.pipelines.common import parallel
from src.utils import cli, config

M_LABELLED, DRAWS, PIXEL_N0 = 20, 20, 25
BUDGETS, ALPHAS = [5, 10, 20, 50, 100], [0.05, 0.1, 0.2]


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--only", nargs="*", default=["image", "pixel", "budget"])
    a = ap.parse_args()
    P = config.paper()
    R = P["risk_control"]
    alpha, mpi, mi = P["alpha"], R["min_pixels_per_image_class"], R["min_images_per_class"]
    runs, out = cli.resolve(a, "bound_check")
    if "image" in a.only:
        df = cli.save(parallel(image_bound, [(r, alpha, R["prior_weight"], M_LABELLED, DRAWS, mpi, mi) for r in runs],
                               a.workers), out, "bound_img")
        g = df.groupby(["run", "cond", "cls"])[["bound", "obs"]].mean()
        print(f"image level: bound held in {(g.obs <= g.bound).sum()}/{len(g)} pairs ({(g.obs <= g.bound + 1).mean():.3f} "
              f"within 1 point); rank correlation {g.bound.corr(g.obs, method='spearman'):.3f}; mean bound "
              f"{g.bound.mean():.2f}% vs observed {g.obs.mean():.2f}%")
        print(g.groupby("cond")[["bound", "obs"]].mean().round(2).to_string())
    if "pixel" in a.only:
        df = cli.save(parallel(pixel_bound, [(r, alpha, PIXEL_N0, M_LABELLED, DRAWS, P["min_pixels_per_class"]) for r in runs],
                               a.workers), out, "bound_pixel")
        g = df.groupby(["run", "cond", "cls"])[["pred", "obs", "signed"]].mean()
        print(f"pixel level: {len(g)} pairs; rank correlation with the signed shortfall "
              f"{g.pred.corr(g.signed, method='spearman'):.3f} (clipped {g.pred.corr(g.obs, method='spearman'):.3f}); "
              f"mean predicted {g.pred.mean():.2f} vs observed {g.obs.mean():.2f} points")
    if "budget" in a.only:
        df = cli.save(parallel(budget_binding, [(r, BUDGETS, ALPHAS, mpi, mi) for r in runs], a.workers), out, "budget")
        pd.set_option("display.width", 200)
        print("share of scored (target, class) pairs where the budget forces the full set (rows m, columns alpha):")
        print(df.groupby(["m", "alpha"]).p_binds.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
