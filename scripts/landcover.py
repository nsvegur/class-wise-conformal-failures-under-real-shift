"""Second domain (section 7): OpenEarthMap land cover. Split, train the four models, collect (GPU).

    python -m scripts.landcover split [--split-out FILE]          # writes <oem root>/splits.json
    python -m scripts.landcover bench <model>                     # seconds per iteration (batch 8, 512 crops)
    python -m scripts.landcover train <model> [--iters 20000]     # <oem root>/ckpt/<model>.pt and logs/<model>.log
    python -m scripts.landcover collect <model> [--max-images N] [--out DIR]
Models: deeplabv3_r50, segformer_b2, upernet_convnext_t, dinov2_b. Collection writes
$CCU_OUTPUT_ROOT/oem/signals/oem_<model>/<cond>{.npz,_probs.npz,_regions.csv}; analyse with
CCU_CONFIG_DIR=configs/oem CCU_OUTPUT_ROOT=outputs/oem (README). Needs CUDA.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("CCU_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "configs" / "oem"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from src.data.datasets import openearthmap as oem  # noqa: E402
from src.models.landcover import MODELS, ForCollection, Seg, optimiser  # noqa: E402


@torch.no_grad()
def predict(model, im):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lo = model(oem.normalise(im)[None].cuda())
    return lo.float().softmax(1)[0].half().cpu().numpy()


def miou(model, stems, limit=None):
    inter, union = np.zeros(oem.K), np.zeros(oem.K)
    for s in stems[:limit]:
        im, lbl = oem.load(s)
        p = predict(model, im).argmax(0)
        ok = lbl != oem.IGNORE
        for k in range(oem.K):
            a, b = (p == k) & ok, lbl == k
            inter[k] += (a & b).sum(); union[k] += (a | b).sum()
    iou = inter / np.maximum(union, 1)
    return float(iou[union > 0].mean()), iou


def train(name, iters, bench=False):
    R = oem.root()
    (R / "logs").mkdir(exist_ok=True); (R / "ckpt").mkdir(exist_ok=True)
    torch.manual_seed(oem.SEED)
    sp = oem.load_split()
    model = Seg(name).cuda().train()
    opt, lr = optimiser(model)
    dl = DataLoader(oem.TrainCrops(sp["train"]), batch_size=8, num_workers=6, persistent_workers=True)
    log = open(R / "logs" / f"{name}.log", "a")
    warm, t0, it = min(500, iters // 10), time.time(), 0
    for x, y in dl:
        f = it / warm if it < warm else (1 - (it - warm) / (iters - warm)) ** 0.9  # warm-up, then poly decay
        for g, base in zip(opt.param_groups, (lr, 10 * lr)):
            g["lr"] = base * f
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x).float(), y, ignore_index=oem.IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        it += 1
        if it % 100 == 0 or bench and it % 10 == 0:
            msg = f"{name} it {it}/{iters} loss {loss.item():.3f} {(time.time() - t0) / it:.3f}s/it"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if it >= iters:
            break
    if bench:
        return
    torch.save({"name": name, "state": model.state_dict(), "iters": iters}, R / "ckpt" / f"{name}.pt")
    model.eval()
    m_cal, iou = miou(model, sp["calib"])
    msg = f"{name} DONE calib mIoU {m_cal:.3f} per class " + " ".join(f"{c}={v:.2f}" for c, v in zip(oem.CLASSES, iou))
    for c in sp["targets"]:
        msg += f" | {c} mIoU(first 60) {miou(model, sp['targets'][c], 60)[0]:.3f}"
    print(msg, flush=True); log.write(msg + "\n"); log.close()


def collect(name, out: Path | None, max_images=None, overwrite=False):
    from src.data.pixels import K as K_cfg
    from src.inference.collect import collect_condition
    from src.utils.config import Paths
    assert K_cfg == oem.K, "CCU_CONFIG_DIR must be configs/oem"
    seg = Seg(name)
    seg.load_state_dict(torch.load(oem.root() / "ckpt" / f"{name}.pt", map_location="cpu")["state"])
    model = ForCollection(seg).cuda().eval()
    out = (out or Paths.from_env().outputs / "oem" / "signals") / f"oem_{name}"
    out.mkdir(parents=True, exist_ok=True)
    for cond, ds in oem.conditions(oem.load_split()):
        if max_images:
            ds = Subset(ds, range(min(max_images, len(ds))))
        a, b, r = out / f"{cond}.npz", out / f"{cond}_probs.npz", out / f"{cond}_regions.csv"
        if b.exists() and not overwrite:
            continue
        pixels, probs, reg, _ = collect_condition(model, ds, cond, torch.device("cuda"))
        pd.DataFrame(reg).to_csv(r, index=False)
        np.savez_compressed(a, **pixels)
        np.savez_compressed(b, **probs)
        print(f"[collect] oem_{name} {cond}: {len(ds)} images, {len(pixels['gt'])} pixels, "
              f"accuracy {float(np.mean(pixels['gt'] == pixels['pred'])):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["split", "bench", "train", "collect"])
    ap.add_argument("model", nargs="?", choices=MODELS)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--split-out", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    if a.cmd == "split":
        sp = oem.make_split(a.split_out)
        print({k: len(v) for k, v in sp.items() if k != "targets"}, {c: len(v) for c, v in sp["targets"].items()})
    elif a.cmd == "collect":
        collect(a.model, a.out, a.max_images)
    else:
        train(a.model, 60 if a.cmd == "bench" else a.iters, bench=a.cmd == "bench")


if __name__ == "__main__":
    main()
