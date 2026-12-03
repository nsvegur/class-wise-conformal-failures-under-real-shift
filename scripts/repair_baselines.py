"""Section 6: randomised APS / RAPS, synthetic-powered inference and the gap-adjusted repair (20 labelled images).

    python -m scripts.repair_baselines [--signals DIR ...] [--runs RUN ...] [--out DIR] [--workers N] [--draws 20]

Writes raps_draws.csv, spi_draws.csv and certified_draws.csv (one row per model, target, draw and method), and
certified_aligned.csv: the gap-adjusted variant (named "certified" in the code) on the label draws and scoring of the image-level table (paper numbers).
"""
from src.pipelines.common import parallel
from src.pipelines.repair_baselines import certified, certified_aligned, randomised_aps, synthetic_powered
from src.utils import cli, config


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--draws", type=int, default=20)
    a = ap.parse_args()
    runs, out = cli.resolve(a, "repair_baselines")
    alpha = config.paper()["alpha"]
    for fn, name in ((randomised_aps, "raps_draws"), (synthetic_powered, "spi_draws"), (certified, "certified_draws")):
        cli.save(parallel(fn, [(r, alpha, a.draws) for r in runs], a.workers), out, name)
    cli.save(parallel(certified_aligned, [(r, alpha) for r in runs], a.workers), out, "certified_aligned")


if __name__ == "__main__":
    main()
