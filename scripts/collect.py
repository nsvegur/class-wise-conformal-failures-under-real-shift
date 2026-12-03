"""GPU step: run every model over every condition and store sampled pixels and confusion counts.

    python -m scripts.collect [--runs RUN ...] [--only COND ...] [--out DIR] [--positions-from DIR] [--max-images N]
    python -m scripts.collect --severities 1 2 4 5 --out DIR      # Cityscapes-C at other severities (appendix)
    python -m scripts.collect --size 1024 2048 --out DIR          # full resolution (appendix; no Foggy Cityscapes, IDD-C)
    python -m scripts.collect --dense DIR ...                     # also the full prediction maps (region consensus)
Extra collections go to their own --out folder, so the main run folders are never touched.

--positions-from reuses the pixel positions of an earlier collection and verifies the labels, so the stored logits
can be compared one to one.
"""
import argparse
from pathlib import Path

from torch.utils.data import Subset

from src.data.conditions import build_conditions
from src.inference.collect import collect_run
from src.models.registry import device
from src.utils import config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="condition names")
    ap.add_argument("--out", type=Path, default=None, help="default: $CCU_OUTPUT_ROOT/signals")
    ap.add_argument("--positions-from", type=Path, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--regions-only", action="store_true", help="write only the per-image region statistics")
    ap.add_argument("--severities", type=int, nargs="*", default=None, help="Cityscapes-C severities instead of all conditions")
    ap.add_argument("--size", type=int, nargs=2, default=[512, 1024], metavar=("H", "W"))
    ap.add_argument("--dense", type=Path, default=None, help="folder for the full prediction maps")
    a = ap.parse_args()
    out = a.out or config.Paths.from_env().outputs / "signals"
    full = tuple(a.size) != (512, 1024)
    conds = build_conditions(size=tuple(a.size), severities=a.severities, skip=("foggy_cs", "idd_c") if full else ())
    if a.max_images:
        conds = [(c, Subset(ds, range(min(a.max_images, len(ds))))) for c, ds in conds]
    dev = device()
    for run in a.runs or config.model_runs():
        collect_run(run, out, conds, dev, a.only, a.positions_from, overwrite=a.overwrite, regions_only=a.regions_only,
                    dense_dir=a.dense)


if __name__ == "__main__":
    main()
