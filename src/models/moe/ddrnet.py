"""
DDRNet-23-slim with PatchTopKMoE inserted post-encoder, pre-final-classifier.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.moe.layers import PatchTopKMoE


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        r = self.act(self.bn1(self.conv1(x)))
        r = self.bn2(self.conv2(r))
        s = x if self.shortcut is None else self.shortcut(x)
        return self.act(r + s)


def make_layer(cin, cout, n, stride=1):
    layers = [BasicBlock(cin, cout, stride)]
    for _ in range(n - 1):
        layers.append(BasicBlock(cout, cout))
    return nn.Sequential(*layers)


class FusionDown(nn.Module):
    """High-res -> low-res: strided conv to match resolution + channels."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.conv(x)


class FusionUp(nn.Module):
    """Low-res -> high-res: 1x1 conv + bilinear upsample to match resolution."""
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x, size):
        return F.interpolate(self.conv(x), size=size, mode="bilinear", align_corners=False)


class PPM(nn.Module):
    """Pyramid pooling module. On Apple MPS the adaptive pooling runs on the CPU, because MPS needs the input size to be
    divisible by the bin size; the result is the same."""
    def __init__(self, channels, bins=(1, 2, 3, 6)):
        super().__init__()
        self.bins = bins
        self.pools = nn.ModuleList([nn.AdaptiveAvgPool2d(b) for b in bins])
        inter = channels // len(bins)
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, inter, 1, bias=False), nn.BatchNorm2d(inter), nn.ReLU(inplace=True))
            for _ in bins
        ])
        self.project = nn.Sequential(nn.Conv2d(channels + inter * len(bins), channels, 1, bias=False),
                                      nn.BatchNorm2d(channels), nn.ReLU(inplace=True))

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]
        device = x.device
        feats = [x]
        for pool, conv in zip(self.pools, self.convs):
            pooled = pool(x.cpu()).to(device) if device.type == "mps" else pool(x)
            feats.append(F.interpolate(conv(pooled), size=(H, W), mode="bilinear", align_corners=False))
        return self.project(torch.cat(feats, dim=1))


class MoEDDRNet(nn.Module):
    def __init__(self, num_classes=11, num_experts=4, topk=2, patch_size=8, balance_weight=0.05, dense_gate=False):
        super().__init__()
        HW = 32   # high-res branch width (slim)
        LW1, LW2 = 64, 128  # low-res branch widths at each downsample stage

        self.stem = nn.Sequential(
            nn.Conv2d(3, HW, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(HW), nn.ReLU(inplace=True),
            nn.Conv2d(HW, HW, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(HW), nn.ReLU(inplace=True))
        self.shared1 = make_layer(HW, HW, 2)                    # 1/4
        self.shared2 = make_layer(HW, HW * 2, 2, stride=2)      # 1/8, both branches start here

        self.high3 = make_layer(HW * 2, HW * 2, 2)               # stays 1/8
        self.low3 = make_layer(HW * 2, LW1, 2, stride=2)         # 1/16
        self.fuse_h2l_1 = FusionDown(HW * 2, LW1, stride=2)
        self.fuse_l2h_1 = FusionUp(LW1, HW * 2)

        self.high4 = make_layer(HW * 2, HW * 2, 2)               # stays 1/8
        self.low4 = make_layer(LW1, LW2, 2, stride=2)            # 1/32
        self.fuse_h2l_2 = FusionDown(HW * 2, LW2, stride=4)
        self.fuse_l2h_2 = FusionUp(LW2, HW * 2)

        self.high5 = make_layer(HW * 2, HW * 2, 1)
        self.low5 = make_layer(LW2, LW2, 1)
        self.ppm = PPM(LW2)
        self.fuse_final = FusionUp(LW2, HW * 2)

        self.moe = PatchTopKMoE(HW * 2, num_experts=num_experts, topk=topk, patch_size=patch_size, balance_weight=balance_weight, dense_gate=dense_gate)
        self.classifier = nn.Sequential(
            nn.Conv2d(HW * 2, HW * 2, 3, padding=1, bias=False), nn.BatchNorm2d(HW * 2), nn.ReLU(inplace=True),
            nn.Conv2d(HW * 2, num_classes, 1))
        self.num_experts, self.topk = num_experts, topk

    def forward(self, x, return_analysis=False):
        H, W = x.shape[2], x.shape[3]
        x = self.shared2(self.shared1(self.stem(x)))

        high = self.high3(x)
        low = self.low3(x)
        high, low = high + self.fuse_l2h_1(low, high.shape[2:]), low + self.fuse_h2l_1(high)

        high = self.high4(high)
        low = self.low4(low)
        high, low = high + self.fuse_l2h_2(low, high.shape[2:]), low + self.fuse_h2l_2(high)

        high = self.high5(high)
        low = self.ppm(self.low5(low))
        high = high + self.fuse_final(low, high.shape[2:])

        fused_full = F.interpolate(high, size=(H, W), mode="bilinear", align_corners=False)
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
