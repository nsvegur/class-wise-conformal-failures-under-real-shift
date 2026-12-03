"""GPU step for the second source domain: the three Mapillary-trained models over their conditions.

    python -m scripts.collect_second_source --model {m2f_swin_l,maskformer_r50,dlv3p_r50} [--out DIR] [--smoke]
        [--severities 1 2 4 5] [--grid 2048] [--only COND ...] [--skip-gate]
Default out: $CCU_OUTPUT_ROOT/second_source/runs. Then analyse with CCU_CONFIG_DIR=configs/second_source (README).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from src.inference.second_source import PX, SEVERITY, collect, conditions, gate
from src.models.pretrained.mapillary_trained import MODELS, build, group_matrix
from src.models.registry import device as get_device
from src.utils import config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true", help="2 images per condition and a 4-image gate, into <out>_smoke")
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--severities", type=int, nargs="*", default=None, help="only the corruptions at these severities")
    ap.add_argument("--grid", type=int, default=1024, help="analysis grid long side (full-resolution check: 2048)")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    base = a.out or config.Paths.from_env().outputs / "second_source" / "runs"
    out = Path(str(base) + ("_smoke" if a.smoke else "")) / f"{a.model}_mapillary_pretrained"
    out.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    model = build(a.model).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    G = torch.from_numpy(group_matrix()).to(dev)
    conds = conditions(a.grid, a.severities, a.only)
    json.dump({"model": a.model, "source": MODELS[a.model][1], "family": MODELS[a.model][0], "grid_long_side": a.grid,
               "px_per_image": PX, "severity": SEVERITY, "severities": a.severities, "conditions": [c for c, _ in conds]},
              open(out / "meta.json", "w"), indent=2)
    if not (a.skip_gate or a.severities or a.only) and not os.path.exists(out / "gate.json"):
        gate(model, dev, G, str(out), a.grid, n=4 if a.smoke else 500)
    collect(model, dev, G, str(out), conds, max_images=2 if a.smoke else None)
    print(f"[done] {a.model}", flush=True)


if __name__ == "__main__":
    main()
