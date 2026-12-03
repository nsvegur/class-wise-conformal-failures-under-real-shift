"""The four land-cover models of section 7, trained with one recipe on European OpenEarthMap images:
deeplabv3_r50 (torchvision, ImageNet backbone), segformer_b2 (MiT-B2), upernet_convnext_t (ConvNeXt-T UperNet) and
dinov2_b (DINOv2-B with a linear head on its last four layers). Calling a model returns logits (B, 8, H, W).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.datasets.openearthmap import K

MODELS = ["deeplabv3_r50", "segformer_b2", "upernet_convnext_t", "dinov2_b"]
BASE_LR = {"deeplabv3_r50": 1e-4, "segformer_b2": 6e-5, "upernet_convnext_t": 1e-4, "dinov2_b": 1e-5}


class Seg(nn.Module):
    """Normalised image (B, 3, H, W) -> logits (B, K, H, W). Parameters under `backbone` get the base learning rate."""

    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "deeplabv3_r50":
            from torchvision.models import ResNet50_Weights
            from torchvision.models.segmentation import deeplabv3_resnet50
            m = deeplabv3_resnet50(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V2, num_classes=K)
            self.backbone, self.head = m.backbone, m.classifier
        elif name == "segformer_b2":
            from transformers import SegformerForSemanticSegmentation
            m = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b2", num_labels=K)
            self.backbone, self.head = m.segformer, m.decode_head
        elif name == "upernet_convnext_t":
            from transformers import UperNetForSemanticSegmentation
            m = UperNetForSemanticSegmentation.from_pretrained("openmmlab/upernet-convnext-tiny", num_labels=K,
                                                               ignore_mismatched_sizes=True)
            m.auxiliary_head = None
            self.backbone, self.head = m.backbone, m.decode_head
        elif name == "dinov2_b":
            from transformers import Dinov2Model
            self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-base")
            d = self.backbone.config.hidden_size
            self.head = nn.Sequential(nn.BatchNorm2d(4 * d), nn.Conv2d(4 * d, K, 1))
        else:
            raise ValueError(name)

    def forward(self, x):
        H, W = x.shape[-2:]
        if self.name == "deeplabv3_r50":
            y = self.head(self.backbone(x)["out"])
        elif self.name == "segformer_b2":
            y = self.head(self.backbone(x, output_hidden_states=True).hidden_states)
        elif self.name == "upernet_convnext_t":
            y = self.head(self.backbone.forward_with_filtered_kwargs(x).feature_maps)
        else:
            h, w = (H // 14) * 14, (W // 14) * 14
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
            hs = self.backbone(x, output_hidden_states=True).hidden_states[-4:]
            B, gh, gw = x.shape[0], h // 14, w // 14
            y = self.head(torch.cat([t[:, 1:].transpose(1, 2).reshape(B, -1, gh, gw) for t in hs], 1))
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)


def optimiser(model: Seg):
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    hd = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    lr = BASE_LR[model.name]
    return torch.optim.AdamW([{"params": bb, "lr": lr}, {"params": hd, "lr": 10 * lr}], weight_decay=0.01), lr


class ForCollection(nn.Module):
    """The collection step calls model(images)[0] for the logits (under bf16 autocast)."""

    def __init__(self, seg):
        super().__init__()
        self.seg = seg

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (self.seg(x).float(),)
