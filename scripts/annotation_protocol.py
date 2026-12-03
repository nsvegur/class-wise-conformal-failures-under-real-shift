"""Section 7 robustness check: the measurements of sections 4-6 on Cityscapes-protocol targets (ACDC) vs targets
whose labels were remapped to the Cityscapes classes (BDD100K, Mapillary, IDD).

    python -m scripts.annotation_protocol [--outputs outputs] [--out DIR]

Needs the outputs of measure_coverage, explain_shift and repair. Writes protocol_per_model.csv and protocol_summary.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.pipelines.protocol import by_protocol, summary
from src.utils import config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs", type=Path, default=None, help="default: $CCU_OUTPUT_ROOT")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    O = a.outputs or config.Paths.from_env().outputs
    out = a.out or O / "annotation_protocol"
    out.mkdir(parents=True, exist_ok=True)
    P = config.paper()
    pm = by_protocol(O, P["alpha"], P["min_pixels_per_class"])  # repair at 20 labelled images, as in the main table
    pm.to_csv(out / "protocol_per_model.csv", index=False)
    s = summary(pm)
    s.to_csv(out / "protocol_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
