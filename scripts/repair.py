"""Section 6: the repair and its baselines, pixel level and image level.

    python -m scripts.repair [--signals DIR ...] [--runs RUN ...] [--out DIR] [--extras] [--alpha 0.1]
--extras adds the slower baselines (temperature scaling, APS, union, multi-environment, clustered).
--dataset-out runs only the check with the target's whole dataset left out of the prior at the cross-fitted weight.
"""
from src.pipelines.common import parallel
from src.pipelines.repair import dataset_out_crossfit, image_repair, pixel_repair
from src.utils import cli, config


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--dataset-out", action="store_true")
    a = ap.parse_args()
    P = config.paper()
    alpha = a.alpha or P["alpha"]
    runs, out = cli.resolve(a, "repair" + ("" if alpha == P["alpha"] else f"_a{alpha}"))
    R = P["repair"]
    if a.dataset_out:
        cli.save(parallel(dataset_out_crossfit, [(r, alpha, R["budgets"], R["draws"], R["prior_weight_grid"],
                                                  P["min_pixels_per_class"], R["crossfit_tie"], R["crossfit_min_pixels"],
                                                  R["main_budget"]) for r in runs], a.workers), out, "repair_dataset_out")
        return
    cli.save(parallel(pixel_repair, [(r, alpha, R["budgets"], R["draws"], [R["prior_weight"]], R["prior_weight_grid"],
                                      P["min_pixels_per_class"], a.extras, R["crossfit_tie"], R["crossfit_min_pixels"])
                                     for r in runs], a.workers), out, "repair_pixel")
    C = P["risk_control"]
    cli.save(parallel(image_repair, [(r, alpha, C["budgets"], C["draws"], C["prior_weight"],
                                      C["min_pixels_per_image_class"], C["min_images_per_class"]) for r in runs],
                      a.workers), out, "repair_image")


if __name__ == "__main__":
    main()
