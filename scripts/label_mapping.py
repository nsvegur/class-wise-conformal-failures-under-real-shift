"""Appendix: eta^2 on Mapillary with and without the classes whose mapping to Cityscapes is ambiguous.

    python -m scripts.label_mapping --native-out FILE.npz [--signals DIR ...]   # step 1, needs the Mapillary dataset
    python -m scripts.label_mapping --native FILE.npz [--signals DIR ...] [--runs RUN ...] [--out DIR]   # step 2
The stored file configs/mapillary_native_classes.npz is the output of step 1.
"""
from __future__ import annotations

import numpy as np

from src.pipelines.common import parallel
from src.pipelines.label_mapping import ambiguous_eta2, native_classes
from src.utils import cli, config


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--native-out", default=None)
    ap.add_argument("--native", default="configs/mapillary_native_classes.npz")
    a = ap.parse_args()
    runs, out = cli.resolve(a, "label_mapping")
    if a.native_out:
        np.savez_compressed(a.native_out, **native_classes(runs[0]))
        print(f"wrote {a.native_out}")
        return
    nat = dict(np.load(a.native))
    df = cli.save(parallel(ambiguous_eta2, [(r, nat) for r in runs], a.workers), out, "label_mapping")
    s = df[df.run.isin(config.model_runs("strong"))]
    print(f"public models ({len(s)}): eta^2 {s.eta2_all.mean():.3f} with all classes, {s.eta2_without.mean():.3f} without "
          f"the ambiguous ones; ambiguous classes hold {100 * s.amb_err_share.mean():.1f}% of the errors")


if __name__ == "__main__":
    main()
