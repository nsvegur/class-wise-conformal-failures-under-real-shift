"""One entry point for the 14 models of configs/models.yaml.

Public models download their official checkpoints on first use (Hugging Face, OpenMMLab, the Rein release).
The mixture-of-experts models load our checkpoints from $CCU_CHECKPOINT_ROOT/<run>.pt.
"""
from __future__ import annotations

from pathlib import Path

import torch

from ..utils import config

PRETRAINED_SUFFIX = "_cityscapes_pretrained"


def _load_moe(path: Path, device):
    from .moe.bisenetv2 import MoEBiSeNetV2
    from .moe.ddrnet import MoEDDRNet
    from .moe.segformer import MoESegFormer
    archs = {"bisenetv2": MoEBiSeNetV2, "ddrnet": MoEDDRNet, "segformer": MoESegFormer}
    ckpt = torch.load(path, map_location=device, weights_only=False)  # our own checkpoints (they store an args dict)
    a = ckpt["args"]
    model = archs[a["arch"]](num_classes=a.get("num_classes", 19), num_experts=a["num_experts"], topk=a["topk"],
                             patch_size=a["patch_size"], balance_weight=a["balance_weight"],
                             dense_gate=a.get("dense_gate", False)).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


def load_model(run: str, device) -> torch.nn.Module:
    """Model for a run name from configs/models.yaml, in eval mode with gradients off. Calling it returns a tuple
    whose first element is the logits at input resolution."""
    entry = next((m for m in config.models() if m["run"] == run), None)
    if entry is None:
        raise ValueError(f"unknown run {run!r}; see configs/models.yaml")
    if entry["family"] == "moe":
        model = _load_moe(config.Paths.from_env().checkpoints / f"{run}.pt", device)
    else:
        from .pretrained.registry import build_pretrained
        model = build_pretrained(run[: -len(PRETRAINED_SUFFIX)]).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
