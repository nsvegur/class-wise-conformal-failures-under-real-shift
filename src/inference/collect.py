"""The only GPU step: run a model over a condition and store what every later analysis needs.

Per condition, two files in <out>/<run>/ (the format the analysis code reads, see src/data/pixels.py):
  <cond>.npz        gt, pred, img, row, col at about 500 sampled labelled pixels per image
  <cond>_probs.npz  logits (n, 19) float16 at those pixels, scored (bool), counts (images, 19, 19) full-resolution
                    (true, predicted) pixel counts, pred_agreement (1.0, or agreement with reused positions)

Pixel positions are drawn uniformly among labelled pixels away from a 2-pixel border, with a generator seeded per
condition, so every model sees the same positions. To check against an earlier collection exactly, pass its folder
as `positions_from`: its stored (img, row, col) are reused and the stored labels are verified.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..analysis.regions import image_region_stats
from ..data.datasets.common import collate
from ..data.pixels import K

IGNORE, BORDER = 255, 2


def valid_mask(H, W, device):
    m = torch.ones(H, W, dtype=torch.bool, device=device)
    m[:BORDER, :] = m[-BORDER:, :] = False
    m[:, :BORDER] = m[:, -BORDER:] = False
    return m


@torch.no_grad()
def collect_condition(model, ds, cond: str, device, px_per_image=500, positions: dict | None = None,
                      noise_seed: int = 0, dense: bool = False):
    """Returns (pixels, probs, regions, dense maps or None). dense: also keep the full prediction and label maps
    (uint8, label 255 where unlabelled or on the border), for the cross-model region analysis."""
    rng = np.random.default_rng(zlib.crc32(cond.encode()))
    np.random.seed(noise_seed)  # the noise corruptions draw from numpy's global generator
    px = {k: [] for k in ("gt", "pred", "img", "row", "col")}
    logits_out, counts, regions = [], np.zeros((len(ds), K, K), np.int64), []
    dpred, dgt = [], []
    for i, (imgs, lbls) in enumerate(DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)):
        logits = model(imgs.to(device))[0][0]  # (K, H, W)
        pred = logits.argmax(0)
        lbl = lbls[0].to(device)
        v = (lbl != IGNORE) & (lbl < K) & valid_mask(*lbl.shape, device)
        counts[i] = torch.bincount(lbl[v].long() * K + pred[v], minlength=K * K).view(K, K).cpu().numpy()
        gt_full = torch.where(v, lbl, torch.full_like(lbl, IGNORE)).cpu().numpy()
        regions.append(dict(img=i, **image_region_stats(pred.cpu().numpy().astype(np.uint8), gt_full, K)))
        if dense:
            dpred.append(pred.cpu().numpy().astype(np.uint8)); dgt.append(gt_full.astype(np.uint8))
        if positions is not None:
            sel = positions["img"] == i
            r, c = positions["row"][sel].astype(np.int64), positions["col"][sel].astype(np.int64)
        else:
            rows, cols = torch.nonzero(v, as_tuple=True)
            n = len(rows)
            idx = rng.choice(n, px_per_image, replace=False) if n > px_per_image else np.arange(n)
            r, c = rows.cpu().numpy()[idx], cols.cpu().numpy()[idx]
        if len(r) == 0:
            continue
        rt, ct = torch.from_numpy(r).to(device), torch.from_numpy(c).to(device)
        px["gt"].append(lbl[rt, ct].cpu().numpy().astype(np.uint8))
        px["pred"].append(pred[rt, ct].cpu().numpy().astype(np.uint8))
        px["img"].append(np.full(len(r), i, np.int32))
        px["row"].append(r.astype(np.uint16)); px["col"].append(c.astype(np.uint16))
        logits_out.append(logits[:, rt, ct].T.float().cpu().numpy().astype(np.float16))
    pixels = {k: np.concatenate(v) for k, v in px.items()}
    agree = np.float32(1.0)
    if positions is not None:
        keep = positions["img"] < len(ds)  # all stored pixels, or those of the first images in a smoke test
        assert len(pixels["gt"]) == int(keep.sum()), f"{cond}: {len(pixels['gt'])} pixels vs {int(keep.sum())} stored"
        match = float(np.mean(pixels["gt"] == positions["gt"][keep]))
        assert match > 0.999, f"{cond}: stored labels do not match ({match:.4f})"
        agree = np.float32(np.mean(pixels["pred"] == positions["pred"][keep]))
    probs = dict(logits=np.concatenate(logits_out), scored=np.ones(len(pixels["gt"]), bool),
                 counts=counts.astype(np.int32), pred_agreement=agree)
    return pixels, probs, regions, (dict(pred=np.stack(dpred), gt=np.stack(dgt)) if dense else None)


def collect_run(run: str, out_dir: Path, conditions, device, only=None, positions_from: Path | None = None,
                px_per_image=500, overwrite=False, regions_only=False, dense_dir: Path | None = None):
    """regions_only: write only <cond>_regions.csv (e.g. to add the region statistics to an earlier collection).
    dense_dir: also write <dense_dir>/<run>/<cond>.npz with the full prediction and label maps."""
    import pandas as pd
    from ..models import load_model
    model = load_model(run, device)
    run_dir = Path(out_dir) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    for cond, ds in conditions:
        if only and cond not in only:
            continue
        a, b, r = run_dir / f"{cond}.npz", run_dir / f"{cond}_probs.npz", run_dir / f"{cond}_regions.csv"
        if (r if regions_only else b).exists() and not overwrite:
            continue
        pos = None
        if positions_from is not None:
            f = Path(positions_from) / run / f"{cond}.npz"
            if not f.exists():
                print(f"[collect] {run} {cond}: no stored positions, skipped")
                continue
            pos = dict(np.load(f))
        pixels, probs, reg, dmaps = collect_condition(model, ds, cond, device, px_per_image, pos, dense=dense_dir is not None)
        if dmaps is not None:
            (Path(dense_dir) / run).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(dense_dir) / run / f"{cond}.npz", **dmaps)
        pd.DataFrame(reg).to_csv(r, index=False)
        if not regions_only:
            np.savez_compressed(a, **pixels)
            np.savez_compressed(b, **probs)
        print(f"[collect] {run} {cond}: {len(ds)} images, {len(pixels['gt'])} pixels, "
              f"pred agreement {float(probs['pred_agreement']):.4f}", flush=True)
