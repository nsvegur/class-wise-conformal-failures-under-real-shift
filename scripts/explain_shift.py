"""Section 5: matched between-class error share, class-mix vs confusion decomposition, confusion-change map, and
the per-image whole-wrong-region table (when the inference step wrote <cond>_regions.csv).

    python -m scripts.explain_shift [--signals DIR ...] [--runs RUN ...] [--out DIR]
    python -m scripts.explain_shift --severities 1 2 3 4 5 --severity-signals DIR   # matched eta^2, all severities
"""
from src.pipelines.common import parallel
from src.pipelines.explain import class_mix_vs_confusion, confusion_map, matched_eta2, regions_per_image
from src.utils import cli, config


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--severities", type=int, nargs="+", default=None)
    ap.add_argument("--severity-signals", default=None)
    a = ap.parse_args()
    P = config.paper()
    runs, out = cli.resolve(a, "explain_shift")
    if a.severities:
        cli.save(parallel(matched_eta2, [(r, P["matching"]["draws"], P["matching"]["error_bin"], a.severities,
                                          a.severity_signals) for r in runs], a.workers), out, "eta2_matched_allsev")
        return
    cli.save(parallel(matched_eta2, [(r, P["matching"]["draws"], P["matching"]["error_bin"]) for r in runs], a.workers),
             out, "eta2_matched")
    cli.save(parallel(class_mix_vs_confusion, [(r, P["bootstrap"]["draws"]) for r in runs], a.workers), out,
             "decomposition")
    cli.save(parallel(confusion_map, [(r,) for r in runs], a.workers), out, "confusion_changes")
    regions = parallel(regions_per_image, [(r,) for r in runs], a.workers)
    if any(regions):
        cli.save(regions, out, "regions_per_image")


if __name__ == "__main__":
    main()
