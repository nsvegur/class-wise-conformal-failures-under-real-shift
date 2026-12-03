"""Section 6: weighted conformal prediction under covariate shift (Tibshirani et al., 2019) as a label-free baseline.

    python -m scripts.weighted_conformal [--signals DIR ...] [--runs RUN ...] [--out DIR] [--workers N]

Writes weighted_conformal.csv (one row per model, target and method).
"""
from src.pipelines.common import parallel
from src.pipelines.weighted_conformal import weighted_conformal
from src.utils import cli, config


def main():
    a = cli.parser(__doc__).parse_args()
    runs, out = cli.resolve(a, "weighted_conformal")
    P = config.paper()
    cli.save(parallel(weighted_conformal, [(r, P["alpha"], P["min_pixels_per_class"]) for r in runs], a.workers),
             out, "weighted_conformal")


if __name__ == "__main__":
    main()
