"""Appendix: pseudo-labels from the other models in place of target labels.

    python -m scripts.pseudo_labels [--signals DIR ...] [--runs RUN ...] [--out DIR]
The helpers of each model are all the other configured models found (13 for the main set). Writes pseudo_labels.csv and prints,
per model, the mean shortfall over the natural targets and whether pseudo-labels beat both comparison rules.
"""
from __future__ import annotations

import pandas as pd

from src.pipelines.common import find_runs, parallel
from src.pipelines.pseudo_labels import helps, pseudo_labels
from src.utils import cli, config


def main():
    a = cli.parser(__doc__).parse_args()
    P, C = config.paper(), config.conditions()
    runs, out = cli.resolve(a, "pseudo_labels")
    helpers = find_runs(a.signals or config.load("data")["signals_dirs"])  # always all models, whatever --runs selects
    df = cli.save(parallel(pseudo_labels, [(r, helpers, P["alpha"], P["min_pixels_per_class"]) for r in runs], a.workers),
                  out, "pseudo_labels")
    h = helps(df, C["natural"])
    pd.set_option("display.width", 200)
    print(h.round(2).to_string())
    print(f"pseudo-labels beat synthetic calibration and covariate reweighting in {int(h.helps.sum())}/{len(h)} models")


if __name__ == "__main__":
    main()
