"""Layers shared by the mixture-of-experts models, including the patch-wise expert layer, which follows the PatchConvMoE
design of Pavlitska et al., "Design and Behavior of Sparse Mixture-of-Experts Layers in CNN-based Semantic
Segmentation"."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal


def conv_bn_relu(in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation = 1, bias=False):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

def conv_bn_prelu(in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation = 1, bias=False):
    return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
    )

def patch_size_for_grid(feat_h, feat_w, target_cells=3):
    """Patch size giving a grid of about target_cells x target_cells patches on a (feat_h, feat_w) feature map.

    Pavlitska et al. (Table 2) report the best results at a grid of about 3 x 3 patches, so the grid, not the patch
    size in pixels, is kept fixed across architectures. Returns the divisor of both feat_h and feat_w closest to
    (feat_h + feat_w) / 2 / target_cells, so the patch size always divides the feature map.
    """
    import math
    g = math.gcd(int(feat_h), int(feat_w))
    divisors = sorted(d for d in range(1, g+1) if g % d == 0)
    target = (feat_h + feat_w) / 2.0 / target_cells
    return min(divisors, key=lambda d: abs(d - target))

GateType = Literal["conv_gap", "2conv_gap"]

class PatchTopKMoE(nn.Module):
    """Patch-wise top-k routed convolutional expert layer.

    dense_gate=False: sparse top-k routing (softmax over the top-k gate logits only).
    dense_gate=True: combine all experts with a full softmax over the gate logits. topk_idx and topk_weights
    still report the k highest-weighted experts, so both modes return the same outputs; the combine does not use
    them in this mode.
    """

    def __init__(self, num_channels, num_experts, topk=2, patch_size=8,balance_weight=0.05, expert_fn=None, gate_type: GateType = "conv_gap", dense_gate=False):
        super().__init__()
        assert 1 <= topk <= num_experts
        expert_fn = expert_fn or conv_bn_relu

        self.topk = topk
        self.patch_size = patch_size
        self.balance_weight = balance_weight
        self.dense_gate = dense_gate
        self.experts = nn.ModuleList([expert_fn(num_channels, num_channels) for _ in range(num_experts)])
        if gate_type == "conv_gap":
            self.gate = nn.Conv2d(num_channels, num_experts, kernel_size=3, padding=1)
        else:
            self.gate = nn.Sequential(
                                nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1),
                                nn.Conv2d(num_channels, num_experts, kernel_size=3, padding=1),
                        )

    def forward(self, x):
        B,C,H,W = x.shape
        ps = self.patch_size
        assert H % ps == 0 and W % ps == 0, f"H={H}, W={W} must be divisible by patch_size={ps}"
        gh, gw = H // ps, W // ps

        gate_feat = self.gate(x) # (B,C,H,W)
        patch_logits = F.avg_pool2d(gate_feat, kernel_size=ps) # (B,C,gh,gw)
        pixel_logits = F.interpolate(patch_logits, size=(H,W), mode="nearest") # (B,C,H,W)

        if self.dense_gate:
            full_weight = F.softmax(pixel_logits, dim=1) # (B,E,H,W) all experts combined
            topk_weights, topk_idx = full_weight.topk(self.topk, dim=1) # analysis only
        else:
            topk_vals, topk_idx = pixel_logits.topk(self.topk, dim=1) # (B,k,H,W)
            topk_weights = F.softmax(topk_vals, dim=1) # (B,k,H,W)

            full_weight = torch.zeros_like(pixel_logits) # (B,E,H,W)
            full_weight.scatter_(1, topk_idx, topk_weights)

        expert_outs = torch.stack([e(x) for e in self.experts], dim=1) # (B,E,C,H,W)
        combined = (expert_outs * full_weight.unsqueeze(2)).sum(dim=1) # (B,C,H,W)

        full_probs = F.softmax(patch_logits, dim=1) # (B,E,gh,gw)
        mean_probs = full_probs.mean(dim=(0,2,3)).clamp_min(1e-8) #(E,)
        entropy = -(mean_probs*mean_probs.log()).sum()
        balance_loss = self.balance_weight * (-entropy)

        aux = {
            "expert_outs": expert_outs,   # (B,E,C,H,W) per-expert raw feature output
            "topk_idx": topk_idx,         # (B,k,H,W) which experts were activated, per pixel
            "topk_weights": topk_weights, # (B,k,H,W) their combine weights
            "patch_logits": patch_logits, # (B,E,gh,gw) gate logits per patch
            "balance_loss": balance_loss
        }
        return combined, aux

