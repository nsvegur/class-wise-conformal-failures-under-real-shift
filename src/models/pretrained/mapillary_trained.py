"""Public segmenters trained on Mapillary Vistas (the second source domain, section 7). All predict the 65 Mapillary
v1.2 classes:
    m2f_swin_l      Mask2Former Swin-L   HF facebook/mask2former-swin-large-mapillary-vistas-semantic   (mask, transformer)
    maskformer_r50  MaskFormer R50       HF facebook/maskformer-resnet50-vistas                          (mask, CNN)
    dlv3p_r50       DeepLabV3+ R50-D8    mmseg deeplabv3plus_r50-d8_4xb2-300k_mapillay_v1_65-1280x1280   (pixel, CNN)

Label space: the 19 Cityscapes classes with the mapping of src/data/datasets/mapillary.py (TO_CITYSCAPES). The model's
65-class probabilities p65 (softmax for DeepLabV3+; S / sum S for the mask models, S their semantic score) are summed
within each Cityscapes class: P19[k] = sum of p65 over the classes mapped to k, and the stored "logits" are log P19
(probability on unmapped classes is dropped when they are renormalised). Each model runs at its official test size:
the mask models at long side 2048 (detectron2 MIN/MAX_SIZE_TEST), DeepLabV3+ at mmseg Resize (2048, 1024) keep_ratio.
"""
from __future__ import annotations

import json
import os
import pickle
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...data.datasets.cityscapes import CLASS_NAMES
from ...data.datasets.common import to_tensor_normalized
from ...data.datasets.mapillary import DATA_ROOT as MAP_ROOT, TO_CITYSCAPES
from .base import MASK_EPS
from .deeplabv3plus import DepthwiseSeparableASPPHead, ResNetV1c

K, K65 = 19, 65
MODELS = {
    "m2f_swin_l": ("mask", "facebook/mask2former-swin-large-mapillary-vistas-semantic"),
    "maskformer_r50": ("mask", "facebook/maskformer-resnet50-vistas"),
    "dlv3p_r50": ("pixel", "https://download.openmmlab.com/mmsegmentation/v0.5/deeplabv3plus/"
                           "deeplabv3plus_r50-d8_4xb2-300k_mapillay_v1_65-1280x1280/"
                           "deeplabv3plus_r50-d8_4xb2-300k_mapillay_v1_65-1280x1280_20230301_110504-655f8e43.pth"),
}


def map_names():
    with open(os.path.join(MAP_ROOT, "config.json")) as f:
        labels = json.load(f)["labels"]
    return [c["name"] for c in labels], [c["readable"] for c in labels]


def group_matrix() -> np.ndarray:
    """(65, 19) 0/1 matrix: Mapillary class j belongs to Cityscapes class k."""
    names, _ = map_names()
    G = np.zeros((K65, K), np.float32)
    for j in range(K65):
        if names[j] in TO_CITYSCAPES:
            G[j, CLASS_NAMES.index(TO_CITYSCAPES[names[j]])] = 1
    assert (G.sum(0) > 0).all(), "a Cityscapes class has no Mapillary class"
    return G


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        pass


class _Unpickler(pickle.Unpickler):
    """mmseg 1.x checkpoints pickle mmengine objects in 'meta'; only the tensors are needed."""

    def find_class(self, mod, name):
        if mod.split(".")[0] in ("mmengine", "mmseg", "mmcv"):
            return _Stub
        return super().find_class(mod, name)


_pickle = types.ModuleType("pickle_stub")
_pickle.__dict__.update({k: getattr(pickle, k) for k in dir(pickle) if not k.startswith("__")})
_pickle.Unpickler = _Unpickler


class DLV3PR50(nn.Module):
    def __init__(self, url):
        super().__init__()
        self.backbone = ResNetV1c(50)
        self.decode_head = DepthwiseSeparableASPPHead(num_classes=K65)
        path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(url))
        if not os.path.exists(path):
            torch.hub.download_url_to_file(url, path, progress=False)
        sd = torch.load(path, map_location="cpu", pickle_module=_pickle, weights_only=False)
        self.load_state_dict({k: v for k, v in sd["state_dict"].items() if not k.startswith("auxiliary_head")}, strict=True)

    def test_size(self, H, W):  # mmseg Resize scale=(2048, 1024), keep_ratio
        s = min(2048 / max(H, W), 1024 / min(H, W))
        return int(H * s + 0.5), int(W * s + 0.5)

    def scores(self, x):
        """(1, 65, h, w) log-probabilities at the input size."""
        logits, _ = self.decode_head(self.backbone(x))
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False).log_softmax(1)


class MaskModel(nn.Module):
    def __init__(self, repo):
        super().__init__()
        if "mask2former" in repo:
            from transformers import Mask2FormerForUniversalSegmentation as M
        else:
            from transformers import MaskFormerForInstanceSegmentation as M
        self.net = M.from_pretrained(repo)
        _, readable = map_names()
        assert [self.net.config.id2label[i] for i in range(K65)] == readable[:K65], "HF class order differs from config.json"

    def test_size(self, H, W):  # detectron2 MIN_SIZE_TEST = MAX_SIZE_TEST = 2048
        s = 2048 / max(H, W)
        return int(H * s + 0.5), int(W * s + 0.5)

    def scores(self, x):
        H, W = x.shape[2:]
        xp = F.pad(x, (0, (-W) % 32, 0, (-H) % 32))  # 0 = the mean colour after normalisation
        out = self.net(pixel_values=xp)
        S = torch.einsum("bqc,bqhw->bchw", out.class_queries_logits.softmax(-1)[..., :-1], out.masks_queries_logits.sigmoid())
        S = F.interpolate(S, size=xp.shape[2:], mode="bilinear", align_corners=False)[:, :, :H, :W].clamp_min(MASK_EPS)
        return (S / S.sum(1, keepdim=True)).log()


def build(name: str) -> nn.Module:
    kind, src = MODELS[name]
    return DLV3PR50(src) if kind == "pixel" else MaskModel(src)


@torch.no_grad()
def predict(model, img_uint8, grid_hw, device, G):
    """uint8 HWC image at grid size -> (65-class log-probabilities, 19-class logits log P19), both on the grid. The
    model runs on the image resized to its test size."""
    x = to_tensor_normalized(img_uint8)[None].to(device)
    xi = F.interpolate(x, size=model.test_size(*grid_hw), mode="bilinear", align_corners=False)
    lp = F.interpolate(model.scores(xi), size=grid_hw, mode="bilinear", align_corners=False)[0].log_softmax(0)
    return lp, torch.einsum("chw,ck->khw", lp.exp(), G).clamp_min(MASK_EPS).log()
