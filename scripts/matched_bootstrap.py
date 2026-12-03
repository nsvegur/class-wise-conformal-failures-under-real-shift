"""Matched gap with image-bootstrap intervals (calibration, natural and synthetic images all resampled).

Per model and draw: resample calibration images (-> thresholds), each natural test set and the pooled synthetic
images with replacement, match by per-image error rate as in the paper, and compute the gap (natural minus synthetic
class-wise coverage loss), averaged over the seven natural test sets. Interval: 2.5-97.5 percentiles over draws.

    python -m scripts.matched_bootstrap [--signals DIR ...] [--runs RUN ...] [--out DIR] [--workers N]
Writes matched_bootstrap.csv (one row per model).
"""
import numpy as np

from src.analysis.matching import ImagePool, matched_ids
from src.conformal.class_conditional import mondrian_thresholds
from src.data.pixels import K, load_pixels
from src.pipelines.common import load_pooled, parallel, run_name
from src.pipelines.coverage import _class_cov, _loss
from src.utils import cli, config
from src.utils.seeding import rng_for

DRAWS, ALPHA, BIN, MIN_PX = 200, 0.1, 0.05, 200


def boot_ids(n, rng):
    return rng.integers(0, n, n)


def one_run(run_dir):
    run, C = run_name(run_dir), config.conditions()
    src = ImagePool(load_pixels(run_dir, C["source"]))
    syn = ImagePool(load_pooled(run_dir, C["synthetic"]))
    nats = {c: ImagePool(x) for c in C["natural"] if (x := load_pixels(run_dir, c)) is not None}
    rng = rng_for(run, "matched_boot")
    gaps = []
    for _ in range(DRAWS):
        ci = boot_ids(src.n_images, rng)
        px = src.pixel_index(ci)
        q = mondrian_thresholds(src.s[px], src.gt[px], K, ALPHA)
        si = boot_ids(syn.n_images, rng)
        g = []
        for nat in nats.values():
            ni = boot_ids(nat.n_images, rng)
            a, b, _ = matched_ids(nat.rate[ni], syn.rate[si], rng, BIN)
            if len(a) < 2:
                continue
            cn, nn = _class_cov(nat, nat.pixel_index(ni[a]), q)
            cs, ns = _class_cov(syn, syn.pixel_index(si[b]), q)
            ok = (nn >= MIN_PX) & (ns >= MIN_PX)
            g.append(_loss(cn, ok, ALPHA) - _loss(cs, ok, ALPHA))
        gaps.append(np.nanmean(g))
    gaps = np.array(gaps)
    return dict(run=run, gap=gaps.mean(), lo=np.percentile(gaps, 2.5), hi=np.percentile(gaps, 97.5))


def main():
    a = cli.parser(__doc__).parse_args()
    runs, out = cli.resolve(a, "matched_bootstrap")
    df = cli.save([[r] for r in parallel(one_run, [(r,) for r in runs], a.workers)], out, "matched_bootstrap")
    print(df.round(2).to_string())
    print("lower end > 0:", int((df.lo > 0).sum()), "of", len(df))


if __name__ == "__main__":
    main()
