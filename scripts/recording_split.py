"""Section 7 robustness check: the repair when labelled and test images come from different recordings.

    python -m scripts.recording_split [--signals DIR ...] [--runs RUN ...] [--out DIR] [--workers N]
    python -m scripts.recording_split --build-groups     # rewrite configs/recording_groups.json (needs the datasets)

Writes recording_split.csv: one row per model, target, budget, draw, split (random / sequence), level and method.
For the second source, set CCU_CONFIG_DIR=configs/second_source.
"""
import json

from src.data import recordings
from src.pipelines.common import parallel
from src.pipelines.robustness import recording_split
from src.utils import cli, config


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--build-groups", action="store_true")
    a = ap.parse_args()
    P = config.paper()
    S = P["recording_split"]
    path = config.ROOT / S["groups"]
    if a.build_groups:
        G = recordings.build()
        json.dump(G, open(path, "w"))
        print(f"wrote {path}: " + ", ".join(f"{k} {len(v)} images / {len(set(v))} recordings" for k, v in G.items()))
        return
    G = recordings.load(path)
    runs, out = cli.resolve(a, "recording_split")
    R, C = P["repair"], P["risk_control"]
    cli.save(parallel(recording_split, [(r, G, P["alpha"], S["budgets"], S["draws"], R["prior_weight_grid"],
                                         R["prior_weight"], C["prior_weight"], P["min_pixels_per_class"],
                                         C["min_pixels_per_image_class"], C["min_images_per_class"], R["crossfit_tie"],
                                         R["crossfit_min_pixels"]) for r in runs], a.workers), out, "recording_split")


if __name__ == "__main__":
    main()
