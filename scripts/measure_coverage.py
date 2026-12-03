"""Section 4: class-wise coverage of clean-calibrated thresholds on every condition, the matched comparison, and the
no-shift validity check (random image splits of the clean Cityscapes images; skipped at other alphas).

    python -m scripts.measure_coverage [--signals DIR ...] [--runs RUN ...] [--out DIR] [--alpha 0.1]
    python -m scripts.measure_coverage --severities 1 2 3 4 5 --severity-signals DIR   # robustness: all severities

With --severities only the matched comparison is run, pooling the corruptions at those severities (files
<cond>_s<k>.npz in DIR/<run>), and written to matched_coverage_allsev.csv.
"""
from src.pipelines.common import parallel
from src.pipelines.coverage import class_coverage_table, matched_coverage_loss
from src.pipelines.validity import no_shift_validity
from src.utils import cli, config


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--alpha", type=float, default=None, help="miss level (default: configs/paper.yaml)")
    ap.add_argument("--severities", type=int, nargs="+", default=None)
    ap.add_argument("--severity-signals", default=None)
    a = ap.parse_args()
    P = config.paper()
    alpha = a.alpha or P["alpha"]
    runs, out = cli.resolve(a, "measure_coverage" + ("" if alpha == P["alpha"] else f"_a{alpha}"))
    M = P["matching"]
    if a.severities:
        cli.save(parallel(matched_coverage_loss, [(r, alpha, M["draws"], M["error_bin"], P["min_pixels_per_class"], None,
                                                   a.severities, a.severity_signals) for r in runs], a.workers), out,
                 "matched_coverage_allsev")
        return
    cli.save(parallel(class_coverage_table, [(r, alpha, P["bootstrap"]["draws"]) for r in runs], a.workers), out,
             "class_coverage")
    cli.save(parallel(matched_coverage_loss, [(r, alpha, M["draws"], M["error_bin"], P["min_pixels_per_class"])
                                              for r in runs], a.workers), out, "matched_coverage")
    if alpha == P["alpha"]:
        C = P["risk_control"]
        res = parallel(no_shift_validity, [(r, alpha, P["validity"]["splits"], P["min_pixels_per_class"],
                                             C["min_pixels_per_image_class"], C["min_images_per_class"]) for r in runs],
                       a.workers)
        cli.save([c for c, _ in res], out, "validity_class")
        cli.save([s for _, s in res], out, "validity_split")


if __name__ == "__main__":
    main()
