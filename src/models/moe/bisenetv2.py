"""
BiSeNetV2 with PatchTopKMoE inserted post-encoder, pre-final-classifier.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.moe.layers import PatchTopKMoE


def conv_bn_relu(cin, cout, k=3, stride=1, pad=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=stride, padding=pad, bias=False),
                          nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DetailBranch(nn.Module):
    """3 stages, stride 2/1/1 per stage -> 1/8 res, 128 channels."""
    def __init__(self):
        super().__init__()
        self.s1 = nn.Sequential(conv_bn_relu(3, 64, stride=2), conv_bn_relu(64, 64))
        self.s2 = nn.Sequential(conv_bn_relu(64, 64, stride=2), conv_bn_relu(64, 64), conv_bn_relu(64, 64))
        self.s3 = nn.Sequential(conv_bn_relu(64, 128, stride=2), conv_bn_relu(128, 128), conv_bn_relu(128, 128))

    def forward(self, x):
        return self.s3(self.s2(self.s1(x)))


class StemBlock(nn.Module):
    """ENet-style parallel conv+maxpool stem -> 1/4 res, 16 channels."""
    def __init__(self, out_ch=16):
        super().__init__()
        self.conv_in = conv_bn_relu(3, out_ch, stride=2)
        self.branch_conv = nn.Sequential(conv_bn_relu(out_ch, out_ch // 2, k=1, pad=0), conv_bn_relu(out_ch // 2, out_ch, stride=2))
        self.branch_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.fuse = conv_bn_relu(out_ch * 2, out_ch)

    def forward(self, x):
        x = self.conv_in(x)
        return self.fuse(torch.cat([self.branch_conv(x), self.branch_pool(x)], dim=1))


class GELayer(nn.Module):
    """Gather and Expand: depthwise separable inverted bottleneck, optional stride-2."""
    def __init__(self, cin, cout, stride=1, expand=6):
        super().__init__()
        hidden = cin * expand
        self.conv1 = conv_bn_relu(cin, cin)
        if stride == 2:
            self.dwconv = nn.Sequential(
                nn.Conv2d(cin, hidden, 3, stride=2, padding=1, groups=cin, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cin, 3, stride=2, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        else:
            self.dwconv = nn.Sequential(
                nn.Conv2d(cin, hidden, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
            self.shortcut = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.proj = nn.Sequential(nn.Conv2d(hidden, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        r = self.proj(self.dwconv(self.conv1(x)))
        return self.act(r + self.shortcut(x))


class ContextEmbedding(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.bn = nn.BatchNorm2d(ch)
        self.conv = nn.Sequential(nn.Conv2d(ch, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.out = nn.Conv2d(ch, ch, 3, padding=1, bias=False)

    def forward(self, x):
        ctx = self.conv(self.bn(self.gap(x)))
        return self.out(x + ctx)


class SemanticBranch(nn.Module):
    """Stem (1/4) -> GE stages down to 1/32, ending in Context Embedding. -> 128 channels @ 1/32."""
    def __init__(self):
        super().__init__()
        self.stem = StemBlock(16)
        self.s3 = nn.Sequential(GELayer(16, 32, stride=2), GELayer(32, 32))
        self.s4 = nn.Sequential(GELayer(32, 64, stride=2), GELayer(64, 64))
        self.s5 = nn.Sequential(GELayer(64, 128, stride=2), GELayer(128, 128), GELayer(128, 128), GELayer(128, 128))
        self.ce = ContextEmbedding(128)

    def forward(self, x):
        x = self.stem(x)
        x = self.s3(x)
        x = self.s4(x)
        x = self.s5(x)
        return self.ce(x)


class BilateralGuidedAggregation(nn.Module):
    """Fuses detail (1/8, 128ch, spatial) and semantic (1/32, 128ch, contextual)
    branches via cross-branch sigmoid gating."""
    def __init__(self, ch=128):
        super().__init__()
        self.detail_dw = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False), nn.BatchNorm2d(ch))
        self.detail_gate = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(ch), nn.AvgPool2d(3, stride=2, padding=1))
        self.sem_dw = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False), nn.BatchNorm2d(ch))
        self.sem_gate = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.Sigmoid())
        self.project = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))

    def forward(self, detail, semantic):
        d_feat = self.detail_dw(detail)                      # (1/8, ch)
        d_gate = torch.sigmoid(self.detail_gate(detail))       # (1/32, ch), downsampled detail as a gate
        s_feat = F.interpolate(self.sem_dw(semantic), size=detail.shape[2:], mode="bilinear", align_corners=False)
        s_gate = self.sem_gate(semantic)                        # (1/32, ch)

        d_out = d_feat * F.interpolate(s_gate, size=detail.shape[2:], mode="bilinear", align_corners=False)
        s_out = s_feat * F.interpolate(d_gate, size=detail.shape[2:], mode="bilinear", align_corners=False)
        return self.project(d_out + s_out)


class MoEBiSeNetV2(nn.Module):
    def __init__(self, num_classes=11, num_experts=4, topk=2, patch_size=8, balance_weight=0.05, dense_gate=False):
        super().__init__()
        self.detail = DetailBranch()
        self.semantic = SemanticBranch()
        self.agg = BilateralGuidedAggregation(128)
        self.moe = PatchTopKMoE(128, num_experts=num_experts, topk=topk, patch_size=patch_size, balance_weight=balance_weight, dense_gate=dense_gate)
        self.classifier = nn.Sequential(conv_bn_relu(128, 128), nn.Conv2d(128, num_classes, 1))
        self.num_experts, self.topk = num_experts, topk

    def forward(self, x, return_analysis=False):
        H, W = x.shape[2], x.shape[3]
        d = self.detail(x)
        s = self.semantic(x)
        fused = self.agg(d, s)
        fused_full = F.interpolate(fused, size=(H, W), mode="bilinear", align_corners=False)
        combined, aux = self.moe(fused_full)
        logits = self.classifier(combined)

        if not return_analysis:
            return logits, aux["balance_loss"]

        B, E, C, Ho, Wo = aux["expert_outs"].shape
        expert_outs_flat = aux["expert_outs"].reshape(B * E, C, Ho, Wo)
        expert_logits_flat = self.classifier(expert_outs_flat)
        Cc, Hc, Wc = expert_logits_flat.shape[1], expert_logits_flat.shape[2], expert_logits_flat.shape[3]
        expert_logits = expert_logits_flat.reshape(B, E, Cc, Hc, Wc)
        expert_probs = F.softmax(expert_logits, dim=2)
        topk_idx_out = F.interpolate(aux["topk_idx"].float(), size=(Hc, Wc), mode="nearest").long()

        analysis = {"expert_probs": expert_probs, "topk_idx": topk_idx_out, "patch_logits": aux["patch_logits"]}
        return logits, aux["balance_loss"], analysis
