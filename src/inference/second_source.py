"""GPU step for the second source domain (section 7): the Mapillary-trained models over their conditions.

No squashing: every image keeps its aspect ratio on an analysis grid with long side 1024 (2048 for the full-resolution
check). Conditions, with the same images as the Cityscapes track wherever the dataset is shared (file names; the
analysis configs/second_source maps them to the role names of the main configs):
    mapillary_c_clean           Mapillary val (sorted) 0-249            clean source calibration
    mapillary_c_<corruption>    Mapillary val 250-399, the 7 Cityscapes-C corruptions at severity 3
    map_ref_val                 Mapillary val 250-399 uncorrupted       no-shift control
    cityscapes_val              all 500 Cityscapes val images           real shift
    acdc_{fog,night,rain,snow}  150 each; bdd_val, idd_val 600 each     real shift
Per condition, <out>/<model>_mapillary_pretrained/<cond>.npz (err, img, gt, pred, row, col, msp at 500 sampled
labelled pixels per image) and <cond>_probs.npz (logits (n, 19) float16, counts, scored, pred_agreement), the format
of src/inference/collect.py. gate.json: 65- and 19-class mIoU on Mapillary val 0-499 (check against published numbers).
Pixel positions come from numpy RandomState(0) per condition, so a rerun writes the same files.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from PIL import Image

from ..data.corruptions import CORRUPTIONS
from ..data.datasets.cityscapes import CLASS_NAMES
from ..models.pretrained.mapillary_trained import K, K65, predict
from .collect import IGNORE, valid_mask

SEVERITY, PX = 3, 500


def grid_size(path, long_side):
    with Image.open(path) as im:
        W, H = im.size
    s = long_side / max(H, W)
    return int(round(H * s)), int(round(W * s))


class Grid:
    """A dataset (with .pairs and .size) at each image's own aspect ratio, long side `long_side`; optionally one
    corruption. Items: (image, label, (image path, label path))."""

    def __init__(self, base, long_side, idx=None, corrupt=None, severity=None):
        self.base, self.long = base, long_side
        self.idx = list(range(len(base.pairs))) if idx is None else list(idx)
        self.corrupt, self.severity = corrupt, severity

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        self.base.size = grid_size(self.base.pairs[j][0], self.long)
        img, lbl = self.base[j]
        if self.corrupt is not None:
            img = self.corrupt(img, self.severity or SEVERITY)
        return np.asarray(img, dtype=np.uint8), np.asarray(lbl, dtype=np.int64), self.base.pairs[j]


def conditions(long_side=1024, severities=None, only=None):
    from ..data.datasets.acdc import CONDITIONS as ACDC, ACDCAdverse
    from ..data.datasets.bdd100k import BDD100k
    from ..data.datasets.cityscapes import Cityscapes
    from ..data.datasets.idd import IDD
    from ..data.datasets.mapillary import Mapillary
    m = Mapillary("validation")  # sorted, all 2000
    if severities:
        return [(f"mapillary_c_{n}_s{k}", Grid(m, long_side, range(250, 400), fn, k)) for k in severities
                for n, fn in CORRUPTIONS.items()]
    conds = [("mapillary_c_clean", Grid(m, long_side, range(0, 250)))]
    conds += [(f"mapillary_c_{n}", Grid(m, long_side, range(250, 400), fn)) for n, fn in CORRUPTIONS.items()]
    conds += [("map_ref_val", Grid(m, long_side, range(250, 400)))]
    conds += [("cityscapes_val", Grid(Cityscapes("val"), long_side))]
    conds += [(f"acdc_{c}", Grid(ACDCAdverse(c, max_n=150), long_side)) for c in ACDC]
    conds += [("bdd_val", Grid(BDD100k("val", max_n=600), long_side)), ("idd_val", Grid(IDD("val", max_n=600), long_side))]
    return [c for c in conds if only is None or c[0] in only]


def gate(model, device, G, out, long_side=1024, n=500):
    """65-class and 19-class mIoU on Mapillary val 0..n-1 at grid resolution (raw labels, nearest)."""
    from ..data.datasets.mapillary import Mapillary
    ds = Grid(Mapillary("validation"), long_side, range(n))
    c65, c19 = np.zeros((K65, K65), np.int64), np.zeros((K, K), np.int64)
    for i in range(len(ds)):
        img, lbl19, (_, lpath) = ds[i]
        raw = np.array(Image.open(lpath).resize((img.shape[1], img.shape[0]), Image.Resampling.NEAREST), dtype=np.int64)
        lp, lg = predict(model, img, img.shape[:2], device, G)
        p65, p19 = lp.argmax(0).cpu().numpy(), lg.argmax(0).cpu().numpy()
        v = raw < K65
        c65 += np.bincount(raw[v] * K65 + p65[v], minlength=K65 * K65).reshape(K65, K65)
        v = lbl19 != IGNORE
        c19 += np.bincount(lbl19[v] * K + p19[v], minlength=K * K).reshape(K, K)
    iou = lambda c: np.diag(c) / np.maximum(c.sum(0) + c.sum(1) - np.diag(c), 1)
    res = dict(images=len(ds), miou65=float(100 * iou(c65)[c65.sum(1) > 0].mean()), miou19=float(100 * iou(c19).mean()),
               iou19={CLASS_NAMES[k]: round(float(100 * iou(c19)[k]), 1) for k in range(K)})
    json.dump(res, open(os.path.join(out, "gate.json"), "w"), indent=2)
    print(f"[gate] mIoU65 {res['miou65']:.2f}  mIoU19 {res['miou19']:.2f}", flush=True)


@torch.no_grad()
def collect(model, device, G, out, conds, max_images=None, seed=0):
    for name, ds in conds:
        f, fp = os.path.join(out, f"{name}.npz"), os.path.join(out, f"{name}_probs.npz")
        if os.path.exists(f) and os.path.exists(fp):
            continue
        n = len(ds) if max_images is None else min(max_images, len(ds))
        rng = np.random.RandomState(seed)
        np.random.seed(seed)  # the noise corruptions draw from numpy's global generator
        o = {k: [] for k in ("err", "img", "gt", "pred", "row", "col", "msp")}
        logits, counts, t0 = [], np.zeros((n, K, K), np.int64), time.time()
        for i in range(n):
            img, lbl, _ = ds[i]
            _, lg = predict(model, img, img.shape[:2], device, G)
            pred_t = lg.argmax(0)
            lbl_t = torch.from_numpy(lbl).to(device)
            v_t = (lbl_t != IGNORE) & (lbl_t < K) & valid_mask(*lbl.shape, device)
            counts[i] = torch.bincount(lbl_t[v_t] * K + pred_t[v_t], minlength=K * K).view(K, K).cpu().numpy()
            v = v_t.cpu().numpy()
            nv = int(v.sum())
            if nv == 0:
                continue
            idx = rng.choice(nv, size=PX, replace=False) if nv > PX else np.arange(nv)
            pred = pred_t.cpu().numpy()
            rows, cols = np.nonzero(v)
            rows, cols = rows[idx], cols[idx]
            lgs = lg[:, torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device)].T.float()
            o["err"].append((pred[rows, cols] != lbl[rows, cols]).astype(np.uint8))
            o["img"].append(np.full(len(idx), i, np.int32))
            o["gt"].append(lbl[rows, cols].astype(np.uint8)); o["pred"].append(pred[rows, cols].astype(np.uint8))
            o["row"].append(rows.astype(np.uint16)); o["col"].append(cols.astype(np.uint16))
            o["msp"].append(lgs.softmax(1).max(1).values.cpu().numpy().astype(np.float32))
            logits.append(lgs.cpu().numpy().astype(np.float16))
        data = {k: np.concatenate(v) for k, v in o.items()}
        lgts = np.concatenate(logits)
        assert (lgts.astype(np.float32).argmax(1) == data["pred"]).mean() > 0.99, "stored logits disagree with pred"
        np.savez_compressed(fp, logits=lgts, counts=counts.astype(np.int32), scored=np.ones(len(lgts), bool),
                            pred_agreement=np.float32(1.0))
        np.savez_compressed(f, **data)
        print(f"[collect] {name}: {n} images, {len(data['err'])} pixels, error {data['err'].mean():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
