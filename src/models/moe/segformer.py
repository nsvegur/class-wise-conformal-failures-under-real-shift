"""
SegFormer-B0-lite with PatchTopKMoE inserted post-decoder-head, pre-classifier.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.moe.layers import PatchTopKMoE


class OverlapPatchEmbed(nn.Module):
    def __init__(self, cin, cout, patch_size, stride):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, kernel_size=patch_size, stride=stride, padding=patch_size // 2)
        self.norm = nn.LayerNorm(cout)

    def forward(self, x):
        x = self.proj(x)
        H, W = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)  # (B,N,C)
        x = self.norm(x)
        return x, H, W


class EfficientAttention(nn.Module):
    """Spatial-reduction self-attention (PVT, SegFormer): keys and values come from a sequence downsampled by a
    strided convolution, which cuts the attention cost from O(N^2) to O(N^2 / sr^2)."""

    def __init__(self, dim, heads, sr_ratio):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.heads, C // self.heads).permute(0, 2, 1, 3)
        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).contiguous().reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
        else:
            x_ = x
        kv = self.kv(x_).reshape(B, -1, 2, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().reshape(B, N, C)
        return self.proj(out)


class MixFFN(nn.Module):
    """MLP with a 3x3 depthwise convolution, which gives SegFormer position information in place of a positional
    encoding."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x, H, W):
        x = self.fc1(x)
        B, N, C = x.shape
        x = x.transpose(1, 2).contiguous().reshape(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        return self.fc2(x)


class Block(nn.Module):
    def __init__(self, dim, heads, sr_ratio, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientAttention(dim, heads, sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MixFFN(dim, dim * mlp_ratio)

    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x), H, W)
        return x


class MixVisionTransformer(nn.Module):
    def __init__(self, in_ch=3, dims=(32, 64, 128), heads=(1, 2, 4), sr_ratios=(4, 2, 1)):
        super().__init__()
        self.embed1 = OverlapPatchEmbed(in_ch, dims[0], patch_size=7, stride=4)
        self.embed2 = OverlapPatchEmbed(dims[0], dims[1], patch_size=3, stride=2)
        self.embed3 = OverlapPatchEmbed(dims[1], dims[2], patch_size=3, stride=2)
        self.block1 = Block(dims[0], heads[0], sr_ratios[0])
        self.block2 = Block(dims[1], heads[1], sr_ratios[1])
        self.block3 = Block(dims[2], heads[2], sr_ratios[2])
        self.norm1 = nn.LayerNorm(dims[0])
        self.norm2 = nn.LayerNorm(dims[1])
        self.norm3 = nn.LayerNorm(dims[2])

    def forward(self, x):
        B = x.shape[0]
        outs = []
        x, H, W = self.embed1(x)
        x = self.block1(x, H, W)
        x = self.norm1(x)
        outs.append(x.transpose(1, 2).contiguous().reshape(B, -1, H, W))
        x = outs[-1]

        x, H, W = self.embed2(x)
        x = self.block2(x, H, W)
        x = self.norm2(x)
        outs.append(x.transpose(1, 2).contiguous().reshape(B, -1, H, W))
        x = outs[-1]

        x, H, W = self.embed3(x)
        x = self.block3(x, H, W)
        x = self.norm3(x)
        outs.append(x.transpose(1, 2).contiguous().reshape(B, -1, H, W))

        return outs  # [1/4, 1/8, 1/16] feature maps


class MLPDecodeHead(nn.Module):
    """SegFormer's all-MLP decoder: project each stage to a common dim,
    upsample all to the finest (1/4) resolution, concat, fuse with 1x1 conv."""

    def __init__(self, dims, embed_dim):
        super().__init__()
        self.projs = nn.ModuleList([nn.Conv2d(d, embed_dim, 1) for d in dims])
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(dims), embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True))

    def forward(self, feats):
        target_size = feats[0].shape[2:]
        projected = []
        for f, proj in zip(feats, self.projs):
            p = proj(f)
            if p.shape[2:] != target_size:
                p = F.interpolate(p, size=target_size, mode="bilinear", align_corners=False)
            projected.append(p)
        return self.fuse(torch.cat(projected, dim=1))


class MoESegFormer(nn.Module):
    def __init__(self, num_classes=11, num_experts=4, topk=2, patch_size=8, balance_weight=0.05, dense_gate=False):
        super().__init__()
        dims = (32, 64, 128)
        self.encoder = MixVisionTransformer(3, dims=dims, heads=(1, 2, 4), sr_ratios=(4, 2, 1))
        decode_dim = 64
        self.decode_head = MLPDecodeHead(dims, decode_dim)

        self.moe = PatchTopKMoE(decode_dim, num_experts=num_experts, topk=topk, patch_size=patch_size, balance_weight=balance_weight, dense_gate=dense_gate)
        self.classifier = nn.Sequential(
            nn.Conv2d(decode_dim, decode_dim, 3, padding=1, bias=False), nn.BatchNorm2d(decode_dim), nn.ReLU(inplace=True),
            nn.Conv2d(decode_dim, num_classes, 1))
        self.num_experts, self.topk = num_experts, topk

    def forward(self, x, return_analysis=False):
        H, W = x.shape[2], x.shape[3]
        feats = self.encoder(x)
        fused = self.decode_head(feats)  # 1/4 resolution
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
