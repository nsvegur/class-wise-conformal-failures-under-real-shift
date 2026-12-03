
import math
import pickle
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pretrained.base import MASK_EPS, PretrainedSegmenter

M2F_R50_URL = ("https://download.openmmlab.com/mmsegmentation/v0.5/mask2former/mask2former_r50_8xb2-90k_cityscapes-512x1024/"
               "mask2former_r50_8xb2-90k_cityscapes-512x1024_20221202_140802-ffd9d750.pth")
REIN_URL = "https://github.com/w1oves/Rein/releases/download/Cityscapes/citys2acdc_40k_rein_head.pth"
DINOV2_L_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
D = 256  # feat / embed channels of the head


def load_mm_checkpoint(url):
    """State dict of an mm-format checkpoint, loaded with torch weights_only=True (no code from the file runs).
    Such checkpoints also pickle training metadata (mmengine HistoryBuffer, numpy arrays in 'message_hub'/'meta');
    those classes are replaced by inert stubs that ignore their arguments, and only names under mmengine.* / numpy.*
    may be stubbed. The metadata is discarded; every state-dict entry must be a tensor."""
    stubs = []
    for _ in range(20):
        try:
            with torch.serialization.safe_globals(stubs):
                ck = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True)
            break
        except pickle.UnpicklingError as e:
            m = re.search(r"Unsupported global: GLOBAL ([\w\.]+)", str(e))
            if not m or not m.group(1).startswith(("mmengine.", "numpy.")):
                raise
            mod, name = m.group(1).rsplit(".", 1)
            stubs.append(type(name, (object,), {"__module__": mod, "__init__": lambda self, *a, **k: None,
                                                "__setstate__": lambda self, state: None}))
    sd = ck.get("state_dict", ck) #type: ignore
    assert all(torch.is_tensor(v) for v in sd.values()), "non-tensor entry in state_dict"
    return sd


# ----------------------------------------------------------------------------- mmcv building blocks
class ConvGN(nn.Module):
    """mmcv ConvModule with GroupNorm(32): .conv, .gn, optional ReLU."""

    def __init__(self, cin, cout, k, bias, act):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=bias)
        self.gn = nn.GroupNorm(32, cout)
        self.act = act

    def forward(self, x):
        x = self.gn(self.conv(x))
        return F.relu(x) if self.act else x


class FFN(nn.Module):
    """mmcv FFN (2 fcs, ReLU, identity added)."""

    def __init__(self, hidden):
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Dropout(0.0)), nn.Linear(hidden, D),
                                    nn.Dropout(0.0))

    def forward(self, x):
        return x + self.layers(x)


class MHA(nn.Module):
    """mmcv MultiheadAttention: positions added to query / key (not to value), identity added."""

    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(D, 8, batch_first=True)

    def forward(self, query, key, value, query_pos=None, key_pos=None, attn_mask=None):
        q = query + query_pos if query_pos is not None else query
        k = key + key_pos if key_pos is not None else key
        return query + self.attn(q, k, value, attn_mask=attn_mask, need_weights=False)[0]


def sine_pos(h, w, device, num_feats=128, temperature=10000):
    """mmdet SinePositionalEncoding(normalize=True, scale=2*pi, eps=1e-6, offset=0) for an all-valid (h, w) mask."""
    eps, scale = 1e-6, 2 * math.pi
    y = torch.arange(1, h + 1, dtype=torch.float32, device=device)[:, None].expand(h, w)
    x = torch.arange(1, w + 1, dtype=torch.float32, device=device)[None, :].expand(h, w)
    y = y / (h + eps) * scale
    x = x / (w + eps) * scale
    dim_t = torch.arange(num_feats, dtype=torch.float32, device=device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_feats)
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), dim=3).view(h, w, -1)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), dim=3).view(h, w, -1)
    return torch.cat((py, px), dim=2).permute(2, 0, 1)[None]  # (1, 2*num_feats, h, w)


def ms_deform_attn(value, shapes, loc, w):
    """mmcv multi_scale_deformable_attn_pytorch. value (B, S, nh, dh), loc (B, Q, nh, L, P, 2) in [0,1], w (B, Q, nh, L, P)."""
    B, _, nh, dh = value.shape
    _, Q, _, L, P, _ = loc.shape
    vals = value.split([h * w_ for h, w_ in shapes], dim=1)
    grids = 2 * loc - 1
    out = []
    for lvl, (h, w_) in enumerate(shapes):
        v = vals[lvl].flatten(2).transpose(1, 2).reshape(B * nh, dh, h, w_)
        g = grids[:, :, :, lvl].transpose(1, 2).flatten(0, 1)
        out.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
    w = w.transpose(1, 2).reshape(B * nh, 1, Q, L * P)
    o = (torch.stack(out, dim=-2).flatten(-2) * w).sum(-1).view(B, nh * dh, Q)
    return o.transpose(1, 2).contiguous()


class MSDeformAttn(nn.Module):
    """mmcv MultiScaleDeformableAttention (batch_first, 8 heads, 3 levels, 4 points)."""

    def __init__(self, heads=8, levels=3, points=4):
        super().__init__()
        self.h, self.l, self.p = heads, levels, points
        self.sampling_offsets = nn.Linear(D, heads * levels * points * 2)
        self.attention_weights = nn.Linear(D, heads * levels * points)
        self.value_proj = nn.Linear(D, D)
        self.output_proj = nn.Linear(D, D)

    def forward(self, query, query_pos, ref, shapes):
        B, Q, _ = query.shape
        identity, value = query, query
        q = query + query_pos
        v = self.value_proj(value).view(B, value.shape[1], self.h, -1)
        off = self.sampling_offsets(q).view(B, Q, self.h, self.l, self.p, 2)
        aw = self.attention_weights(q).view(B, Q, self.h, self.l * self.p).softmax(-1).view(B, Q, self.h, self.l, self.p)
        norm = torch.tensor([[w_, h] for h, w_ in shapes], dtype=q.dtype, device=q.device)  # (L, 2) as (w, h)
        loc = ref[:, :, None, :, None, :] + off / norm[None, None, None, :, None, :]
        return identity + self.output_proj(ms_deform_attn(v, shapes, loc, aw))


class EncLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = MSDeformAttn()
        self.norms = nn.ModuleList([nn.LayerNorm(D), nn.LayerNorm(D)])
        self.ffn = FFN(1024)

    def forward(self, q, pos, ref, shapes):
        q = self.norms[0](self.self_attn(q, pos, ref, shapes))
        return self.norms[1](self.ffn(q))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([EncLayer() for _ in range(6)])

    def forward(self, q, pos, ref, shapes):
        for layer in self.layers:
            q = layer(q, pos, ref, shapes)
        return q


class MSDeformAttnPixelDecoder(nn.Module):
    """mmdet MSDeformAttnPixelDecoder: deformable encoder on the 3 coarsest levels, FPN step to stride 4."""

    def __init__(self, in_channels, strides=(4, 8, 16, 32)):
        super().__init__()
        self.strides, self.n_in, self.n_enc = strides, len(in_channels), 3
        self.input_convs = nn.ModuleList([ConvGN(in_channels[i], D, 1, True, False)
                                          for i in range(self.n_in - 1, self.n_in - self.n_enc - 1, -1)])
        self.encoder = Encoder()
        self.level_encoding = nn.Embedding(self.n_enc, D)
        self.lateral_convs = nn.ModuleList([ConvGN(in_channels[0], D, 1, False, False)])
        self.output_convs = nn.ModuleList([ConvGN(D, D, 3, False, True)])
        self.mask_feature = nn.Conv2d(D, D, 1)

    def forward(self, feats):
        B = feats[0].shape[0]
        inputs, poss, refs, shapes = [], [], [], []
        for i in range(self.n_enc):
            lvl = self.n_in - i - 1
            f = feats[lvl]
            h, w = f.shape[-2:]
            inputs.append(self.input_convs[i](f).flatten(2).permute(0, 2, 1))
            pos = sine_pos(h, w, f.device) + self.level_encoding.weight[i].view(1, -1, 1, 1)
            poss.append(pos.flatten(2).permute(0, 2, 1).expand(B, -1, -1))
            s = self.strides[lvl]  # mmdet MlvlPointGenerator (offset 0.5), normalised by (w, h) * stride
            ys, xs = torch.meshgrid((torch.arange(h, device=f.device) + 0.5) * s, (torch.arange(w, device=f.device) + 0.5) * s,
                                    indexing="ij")
            refs.append(torch.stack([xs.reshape(-1) / (w * s), ys.reshape(-1) / (h * s)], -1))
            shapes.append((h, w))
        ref = torch.cat(refs, 0)[None, :, None].repeat(B, 1, self.n_enc, 1).to(feats[0].dtype)
        mem = self.encoder(torch.cat(inputs, 1), torch.cat(poss, 1), ref, shapes).permute(0, 2, 1)
        outs = [x.reshape(B, -1, h, w) for x, (h, w) in zip(mem.split([h * w for h, w in shapes], dim=-1), shapes)]
        cur = self.lateral_convs[0](feats[0])
        y = cur + F.interpolate(outs[-1], size=cur.shape[-2:], mode="bilinear", align_corners=False)
        outs.append(self.output_convs[0](y))
        return self.mask_feature(outs[-1]), outs[:3]  # mask features (stride 4), memories low -> high resolution


class DecLayer(nn.Module):
    """mmdet Mask2FormerTransformerDecoderLayer: masked cross-attn -> norm -> self-attn -> norm -> FFN -> norm."""

    def __init__(self):
        super().__init__()
        self.self_attn, self.cross_attn = MHA(), MHA()
        self.ffn = FFN(2048)
        self.norms = nn.ModuleList([nn.LayerNorm(D) for _ in range(3)])

    def forward(self, q, key, qpos, kpos, mask):
        q = self.norms[0](self.cross_attn(q, key, key, qpos, kpos, attn_mask=mask))
        q = self.norms[1](self.self_attn(q, q, q, qpos, qpos))
        return self.norms[2](self.ffn(q))


class TransformerDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([DecLayer() for _ in range(9)])
        self.post_norm = nn.LayerNorm(D)


class Mask2FormerHead(nn.Module):
    """mmseg/mmdet Mask2FormerHead. rein=True: Rein's variant (queries come from the backbone's Rein tokens:
    query_pos = Rein queries, query_feat = querys2feat(Rein queries); no query_embed / query_feat tables)."""

    def __init__(self, in_channels, num_classes=19, num_queries=100, rein=False):
        super().__init__()
        self.rein = rein
        self.pixel_decoder = MSDeformAttnPixelDecoder(in_channels)
        self.transformer_decoder = TransformerDecoder()
        self.level_embed = nn.Embedding(3, D)
        if rein:
            self.querys2feat = nn.Linear(D, D)
        else:
            self.query_embed = nn.Embedding(num_queries, D)
            self.query_feat = nn.Embedding(num_queries, D)
        self.cls_embed = nn.Linear(D, num_classes + 1)
        self.mask_embed = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D))

    def _head(self, q, mask_feat, size):
        q = self.transformer_decoder.post_norm(q)
        cls, emb = self.cls_embed(q), self.mask_embed(q)
        mask = torch.einsum("bqc,bchw->bqhw", emb, mask_feat)
        am = F.interpolate(mask, size, mode="bilinear", align_corners=False)
        am = (am.flatten(2).unsqueeze(1).repeat(1, 8, 1, 1).flatten(0, 1).sigmoid() < 0.5).detach()
        return cls, mask, am

    def forward(self, feats, rein_queries=None):
        """-> (class logits (B, Q, C+1), mask logits (B, Q, h4, w4), mask features (B, D, h4, w4)) of the last layer."""
        B = feats[0].shape[0]
        mask_feat, mems = self.pixel_decoder(feats)
        keys, kpos = [], []
        for i in range(3):
            h, w = mems[i].shape[-2:]
            keys.append(mems[i].flatten(2).permute(0, 2, 1) + self.level_embed.weight[i].view(1, 1, -1))
            kpos.append(sine_pos(h, w, mems[i].device).flatten(2).permute(0, 2, 1).expand(B, -1, -1))
        if self.rein:
            qpos = rein_queries.expand(B, -1, -1) if rein_queries.ndim == 3 else rein_queries[None].expand(B, -1, -1) #type: ignore
            q = self.querys2feat(qpos)
        else:
            qpos = self.query_embed.weight[None].repeat(B, 1, 1)
            q = self.query_feat.weight[None].repeat(B, 1, 1)
        cls, mask, am = self._head(q, mask_feat, mems[0].shape[-2:])
        for i, layer in enumerate(self.transformer_decoder.layers):
            lvl = i % 3
            am = am & (am.sum(-1) != am.shape[-1]).unsqueeze(-1)  # a query that masks everything attends to all
            q = layer(q, keys[lvl], qpos, kpos[lvl], am)
            cls, mask, am = self._head(q, mask_feat, mems[(i + 1) % 3].shape[-2:])
        return cls, mask, mask_feat


def semantic_scores(cls, mask, size):
    """mmseg Mask2FormerHead.predict: upsample mask logits to `size`, then S = softmax(cls)[..., :-1] x sigmoid(mask)."""
    mask = F.interpolate(mask, size=size, mode="bilinear", align_corners=False)
    return torch.einsum("bqc,bqhw->bchw", cls.softmax(-1)[..., :-1], mask.sigmoid())


class Bottleneck(nn.Module):
    """torchvision / mmdet ResNet 'pytorch' style (stride on the 3x3 conv)."""

    def __init__(self, cin, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(cin, planes, 1, bias=False), nn.BatchNorm2d(planes)
        self.conv2, self.bn2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False), nn.BatchNorm2d(planes)
        self.conv3, self.bn3 = nn.Conv2d(planes, planes * 4, 1, bias=False), nn.BatchNorm2d(planes * 4)
        self.downsample = downsample

    def forward(self, x):
        o = F.relu(self.bn1(self.conv1(x)))
        o = F.relu(self.bn2(self.conv2(o)))
        o = self.bn3(self.conv3(o))
        return F.relu(o + (self.downsample(x) if self.downsample is not None else x))


class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        cin = 64
        for i, (n, s) in enumerate(zip((3, 4, 6, 3), (1, 2, 2, 2))):
            planes = 64 * 2 ** i
            down = nn.Sequential(nn.Conv2d(cin, planes * 4, 1, s, bias=False), nn.BatchNorm2d(planes * 4))
            blocks = [Bottleneck(cin, planes, s, down)] + [Bottleneck(planes * 4, planes) for _ in range(n - 1)]
            cin = planes * 4
            setattr(self, f"layer{i + 1}", nn.Sequential(*blocks))

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        outs = []
        for i in range(1, 5):
            x = getattr(self, f"layer{i}")(x)
            outs.append(x)
        return outs  # strides 4, 8, 16, 32


class Mask2FormerR50(PretrainedSegmenter):
    """Test protocol (official config): whole 1024x2048 image (size divisor 32: no padding needed)."""
    output_kind = "mask_scores"

    def __init__(self):
        super().__init__(infer_size=(1024, 2048))
        self.backbone = ResNet50()
        self.decode_head = Mask2FormerHead([256, 512, 1024, 2048])
        self.load_state_dict(load_mm_checkpoint(M2F_R50_URL), strict=True)

    def forward_native(self, x):
        f = self.backbone(x)
        cls, mask, mask_feat = self.decode_head(f)
        scores = semantic_scores(cls, mask, x.shape[2:]).clamp_min(MASK_EPS).log()
        feats = {"pen": mask_feat, "mid": f[2]}
        if self.lae:  # ResNet layer1, layer2, layer4 (strides 4, 8, 32), as for DeepLabV3+
            feats.update(d1=f[0], d2=f[1], d3=f[3])
        return scores, feats


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1024))

    def forward(self, x):
        return x * self.gamma


class DinoAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.proj = nn.Linear(1024, 3072), nn.Linear(1024, 1024)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, 16, C // 16).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


class DinoMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(1024, 4096), nn.Linear(4096, 1024)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class DinoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.attn, self.ls1 = nn.LayerNorm(1024, eps=1e-6), DinoAttn(), LayerScale()
        self.norm2, self.mlp, self.ls2 = nn.LayerNorm(1024, eps=1e-6), DinoMlp(), LayerScale()

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class LoRAReins(nn.Module):
    """Rein adapters (rein/models/backbones/reins.py, LoRAReins with link_token_to_query): after every block,
    patch tokens attend to 100 learnable per-layer tokens and get a scaled residual update; the tokens of all
    layers also produce the 100 object queries for the head."""

    def __init__(self, layers=24, dim=1024, tokens=100, lora=16, qdim=256):
        super().__init__()
        self.layers, self.dim = layers, dim
        self.learnable_tokens_a = nn.Parameter(torch.zeros(layers, tokens, lora))
        self.learnable_tokens_b = nn.Parameter(torch.zeros(layers, lora, dim))
        self.scale = nn.Parameter(torch.tensor(1e-3))
        self.mlp_token2feat, self.mlp_delta_f = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.transform, self.merge = nn.Linear(dim, qdim), nn.Linear(qdim * 3, qdim)

    def tokens(self, layer=None):
        if layer is None:
            return self.learnable_tokens_a @ self.learnable_tokens_b
        return self.learnable_tokens_a[layer] @ self.learnable_tokens_b[layer]

    def forward(self, x, layer):
        cls, f = x[:, :1], x[:, 1:]
        t = self.tokens(layer)
        attn = F.softmax(torch.einsum("bnc,mc->bnm", f, t) * self.dim ** -0.5, dim=-1)
        delta = torch.einsum("bnm,mc->bnc", attn[:, :, 1:], self.mlp_token2feat(t[1:]))
        delta = self.mlp_delta_f(delta + f)
        return torch.cat([cls, f + delta * self.scale], 1)

    def queries(self):
        t = self.transform(self.tokens()).permute(1, 2, 0)  # (tokens, qdim, layers)
        t = torch.cat([F.max_pool1d(t, kernel_size=self.layers), F.avg_pool1d(t, kernel_size=self.layers), t[:, :, -1:]], -1)
        return self.merge(t.flatten(-2, -1))  # (tokens, qdim)


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 1024, 16, 16)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class ReinsDinoViT(nn.Module):
    """DINOv2 ViT-L as converted by Rein's tools/convert_models/convert_dinov2.py (patch 14 -> 16 by bicubic
    interpolation of the patch-embedding kernel, 37x37 -> 64x64 position grid for 1024x1024 windows)."""
    out_indices = (7, 11, 15, 23)

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1024))
        self.pos_embed = nn.Parameter(torch.zeros(1, 64 * 64 + 1, 1024))
        self.mask_token = nn.Parameter(torch.zeros(1, 1024))  # unused at test time; kept so the DINOv2 load is strict
        self.blocks = nn.ModuleList([DinoBlock() for _ in range(24)])
        self.norm = nn.LayerNorm(1024, eps=1e-6)  # unused by Rein; kept for the strict load
        self.reins = LoRAReins()

    def forward(self, x, keep=()):
        """-> 4 maps for the head (strides 4, 8, 16, 32 by resizing layers 8/12/16/24), Rein queries, {idx: map}."""
        B, _, H, W = x.shape
        h, w = H // 16, W // 16
        t = self.patch_embed(x)
        assert self.pos_embed.shape[1] == h * w + 1 and h == w, "Rein runs on 1024x1024 windows only"
        t = torch.cat([self.cls_token.expand(B, -1, -1), t], 1) + self.pos_embed
        outs, taps = [], {}
        for i, blk in enumerate(self.blocks):
            t = self.reins(blk(t), i)
            if i in self.out_indices or i in keep:
                m = t[:, 1:].permute(0, 2, 1).reshape(B, -1, h, w)
                if i in self.out_indices:
                    outs.append(m)
                if i in keep:
                    taps[i] = m
        outs[0] = F.interpolate(outs[0], scale_factor=4, mode="bilinear", align_corners=False)
        outs[1] = F.interpolate(outs[1], scale_factor=2, mode="bilinear", align_corners=False)
        outs[3] = F.interpolate(outs[3], scale_factor=0.5, mode="bilinear", align_corners=False)
        return outs, self.reins.queries(), taps


def convert_dinov2(sd, kernel=16, grid=64):
    """Rein's convert_dinov2.py, same operations: bicubic resize of the patch kernel and of the position grid."""
    sd = dict(sd)
    sd["patch_embed.proj.weight"] = F.interpolate(sd["patch_embed.proj.weight"].float(), size=(kernel, kernel),
                                                  mode="bicubic", align_corners=False)
    pos = sd["pos_embed"]
    cls, tok = pos[:, :1], pos[:, 1:]
    n = int(tok.shape[1] ** 0.5)
    tok = F.interpolate(tok.reshape(1, n, n, -1).permute(0, 3, 1, 2), size=(grid, grid), mode="bicubic", align_corners=False)
    sd["pos_embed"] = torch.cat([cls, tok.permute(0, 2, 3, 1).reshape(1, grid * grid, -1)], 1)
    return sd


class Rein(PretrainedSegmenter):
    """Test protocol (official config): image resized to 1024x2048, mmseg slide with 1024x1024 windows and stride
    683 (3 windows), semantic scores averaged on overlaps."""
    output_kind = "mask_scores"
    average_probs = True  # average S over windows, then log (mmseg slide_inference), see base.forward

    def __init__(self):
        super().__init__(infer_size=(1024, 2048), window=(1024, 1024), stride=(683, 683))
        self.backbone = ReinsDinoViT()
        self.decode_head = Mask2FormerHead([1024] * 4, rein=True)
        dino = torch.hub.load_state_dict_from_url(DINOV2_L_URL, map_location="cpu", weights_only=True)
        dino = {f"backbone.{k}": v for k, v in convert_dinov2(dino).items()}
        self.load_state_dict({**dino, **load_mm_checkpoint(REIN_URL)}, strict=True)

    def windows(self, H, W):
        """mmseg slide grid (same rule as SETR)."""
        (wh, ww), (sh, sw) = self.window, self.stride #type: ignore
        ny, nx = max(H - wh + sh - 1, 0) // sh + 1, max(W - ww + sw - 1, 0) // sw + 1
        return [(max(min(iy * sh + wh, H) - wh, 0), max(min(ix * sw + ww, W) - ww, 0)) for iy in range(ny) for ix in range(nx)]

    def forward_native(self, x):
        depth_idx = {"d1": 5, "d2": 11, "mid": 14, "d3": 23}  # same layer choice as SETR (24-layer plain ViT)
        outs, queries, taps = self.backbone(x, keep=set(depth_idx.values()))
        cls, mask, mask_feat = self.decode_head(outs, queries)
        scores = semantic_scores(cls, mask, x.shape[2:])  # S, averaged over windows; log taken in base.forward
        feats = {"pen": mask_feat, "mid": taps[14]}
        if self.lae:
            feats.update(d1=taps[5], d2=taps[11], d3=taps[23])
        return scores, feats
