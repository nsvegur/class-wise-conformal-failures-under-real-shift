import torch
import torch.nn as nn

from src.models.pretrained.base import PretrainedSegmenter
from src.models.pretrained.deeplabv3plus import ConvModule

URL = ("https://download.openmmlab.com/mmsegmentation/v0.5/setr/setr_pup_vit-large_8x1_768x768_80k_cityscapes/"
       "setr_pup_vit-large_8x1_768x768_80k_cityscapes_20211122_155115-f6f37b8f.pth")
DIM, DEPTH, HEADS, PATCH, CROP = 1024, 24, 16, 16, 768


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, DIM, PATCH, stride=PATCH)

    def forward(self, x):
        x = self.projection(x)
        return x.flatten(2).transpose(1, 2), x.shape[2:]


class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Identity()), nn.Linear(4 * DIM, DIM))

    def forward(self, x):
        return self.layers(x)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(DIM, HEADS, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x, need_weights=False)[0]


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(DIM, eps=1e-6), Attn()
        self.ln2, self.ffn = nn.LayerNorm(DIM, eps=1e-6), FFN()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, (CROP // PATCH) ** 2 + 1, DIM))
        self.layers = nn.ModuleList([Layer() for _ in range(DEPTH)])

    def forward(self, x, keep):
        """-> {layer index: (B, DIM, h, w)} for the layers in `keep` (cls token dropped)."""
        t, (h, w) = self.patch_embed(x)
        assert self.pos_embed.shape[1] == h * w + 1, "SETR runs on 768x768 windows only (no pos-embed resize)"
        t = torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], 1) + self.pos_embed
        out = {}
        for i, layer in enumerate(self.layers):
            t = layer(t)
            if i in keep:
                out[i] = t[:, 1:].transpose(1, 2).reshape(t.shape[0], DIM, h, w)
        return out


class SETRUPHead(nn.Module):
    def __init__(self, num_classes=19, channels=256):
        super().__init__()
        self.norm = nn.LayerNorm(DIM, eps=1e-6)
        self.up_convs = nn.ModuleList([nn.Sequential(ConvModule(DIM if i == 0 else channels, channels, 3),
                                                     nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
                                       for i in range(4)])
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(n, c, h, w)
        for up in self.up_convs[:-1]:
            x = up(x)
        pen = self.up_convs[-1][0](x)  # last conv, before the final x2 bilinear upsample (stride 2) #type: ignore
        # the 1x1 classifier reads upsample(pen); a linear upsample commutes with it, so pen at stride 2 is the
        # classifier input sampled on the 512x1024 pipeline grid, at a quarter of the memory
        return self.conv_seg(self.up_convs[-1][1](pen)), pen #type: ignore


class SETRPUP(PretrainedSegmenter):
    def __init__(self):
        super().__init__(infer_size=(1024, 2048), window=(CROP, CROP), stride=(512, 512))
        self.backbone, self.decode_head = ViT(), SETRUPHead()
        sd = torch.hub.load_state_dict_from_url(URL, map_location="cpu", weights_only=True)["state_dict"]
        sd = {k: v for k, v in sd.items() if not k.startswith("auxiliary_head")}
        self.load_state_dict(sd, strict=True)

    def windows(self, H, W):
        """mmseg EncoderDecoder.slide_inference grid: crops at multiples of the stride, the last one shifted back
        so it ends at the border."""
        (wh, ww), (sh, sw) = self.window, self.stride #type: ignore
        ny, nx = max(H - wh + sh - 1, 0) // sh + 1, max(W - ww + sw - 1, 0) // sw + 1
        boxes = []
        for iy in range(ny):
            for ix in range(nx):
                y2, x2 = min(iy * sh + wh, H), min(ix * sw + ww, W)
                boxes.append((max(y2 - wh, 0), max(x2 - ww, 0)))
        return boxes

    def forward_native(self, x):
        # feature depths on a 24-layer plain ViT: layers 6, 12, 24 (d1/d2/d3); mid = layer 15 (an auxiliary-head tap)
        depth_idx = {"d1": 5, "d2": 11, "mid": 14, "d3": 23}
        keep = set(depth_idx.values())
        h = self.backbone(x, keep)
        logits, pen = self.decode_head(h[23])
        feats = {"pen": pen, "mid": h[14]}
        if self.lae:
            feats.update(d1=h[5], d2=h[11], d3=h[23])
        return logits, feats
