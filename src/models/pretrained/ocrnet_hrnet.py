import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pretrained.base import PretrainedSegmenter
from src.models.pretrained.deeplabv3plus import ConvModule

URL = ("https://download.openmmlab.com/mmsegmentation/v0.5/ocrnet/ocrnet_hr48_512x1024_160k_cityscapes/"
       "ocrnet_hr48_512x1024_160k_cityscapes_20200602_191037-dfbf1b0c.pth")
W = 48
STAGES = {2: (1, (W, 2 * W)), 3: (4, (W, 2 * W, 4 * W)), 4: (3, (W, 2 * W, 4 * W, 8 * W))}  # modules, channels


def conv_bn(cin, cout, k, stride=1, relu=True):
    layers = [nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout)]
    return nn.Sequential(*layers, nn.ReLU(inplace=True)) if relu else nn.Sequential(*layers)


class BasicBlock(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.conv2, self.bn2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(out)) + x, inplace=True)


class Bottleneck(nn.Module):

    def __init__(self, cin, planes):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(cin, planes, 1, bias=False), nn.BatchNorm2d(planes)
        self.conv2, self.bn2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False), nn.BatchNorm2d(planes)
        self.conv3, self.bn3 = nn.Conv2d(planes, planes * 4, 1, bias=False), nn.BatchNorm2d(planes * 4)
        self.downsample = conv_bn(cin, planes * 4, 1, relu=False) if cin != planes * 4 else None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)), inplace=True)


class HRModule(nn.Module):

    def __init__(self, chans):
        super().__init__()
        n = len(chans)
        self.branches = nn.ModuleList([nn.Sequential(*[BasicBlock(c) for _ in range(4)]) for c in chans])
        self.fuse_layers = nn.ModuleList()
        for i in range(n):
            row = []
            for j in range(n):
                if j > i:
                    row.append(nn.Sequential(nn.Conv2d(chans[j], chans[i], 1, bias=False), nn.BatchNorm2d(chans[i]),
                                             nn.Upsample(scale_factor=2 ** (j - i), mode="nearest")))
                elif j == i:
                    row.append(nn.Identity())
                else:
                    steps = [conv_bn(chans[j], chans[i] if k == i - j - 1 else chans[j], 3, 2, relu=k < i - j - 1)
                             for k in range(i - j)]
                    row.append(nn.Sequential(*steps))
            self.fuse_layers.append(nn.ModuleList(row))

    def forward(self, xs):
        xs = [b(x) for b, x in zip(self.branches, xs)]
        out = []
        for i, row in enumerate(self.fuse_layers):
            y = 0
            for j, f in enumerate(row): #type: ignore
                z = f(xs[j])
                if j > i and z.shape[2:] != xs[i].shape[2:]:
                    z = F.interpolate(z, size=xs[i].shape[2:], mode="bilinear", align_corners=False)
                y = y + z
            out.append(F.relu(y)) #type: ignore
        return out


class HRNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64)
        self.conv2, self.bn2 = nn.Conv2d(64, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(Bottleneck(64, 64), *[Bottleneck(256, 64) for _ in range(3)])
        prev = [256]
        for s, (n_mod, chans) in STAGES.items():
            trans = []
            for i, c in enumerate(chans):
                if i < len(prev):
                    trans.append(conv_bn(prev[i], c, 3) if prev[i] != c else None)
                else:
                    trans.append(nn.Sequential(conv_bn(prev[-1], c, 3, 2)))
            setattr(self, f"transition{s - 1}", nn.ModuleList([t if t is not None else nn.Identity() for t in trans]))
            setattr(self, f"stage{s}", nn.Sequential(*[HRModule(chans) for _ in range(n_mod)]))
            prev = list(chans)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        ys = [self.layer1(x)]
        outs = {}
        for s, (_, chans) in STAGES.items():
            trans = getattr(self, f"transition{s - 1}")
            xs = [trans[i](ys[i] if i < len(ys) else ys[-1]) for i in range(len(chans))]
            ys = getattr(self, f"stage{s}")(xs)
            outs[s] = ys
        return outs


def resize_concat(xs):
    return torch.cat([xs[0]] + [F.interpolate(x, size=xs[0].shape[2:], mode="bilinear", align_corners=False) for x in xs[1:]], 1)


class FCNHead(nn.Module):

    def __init__(self, c=15 * W, num_classes=19):
        super().__init__()
        self.convs = nn.Sequential(ConvModule(c, c, 1))
        self.conv_seg = nn.Conv2d(c, num_classes, 1)

    def forward(self, x):
        return self.conv_seg(self.convs(x))


class ObjectAttentionBlock(nn.Module):

    def __init__(self, cin=512, ch=256):
        super().__init__()
        self.ch = ch
        self.key_project = nn.Sequential(ConvModule(cin, ch, 1), ConvModule(ch, ch, 1))
        self.query_project = nn.Sequential(ConvModule(cin, ch, 1), ConvModule(ch, ch, 1))
        self.value_project = ConvModule(cin, ch, 1)
        self.out_project = ConvModule(ch, cin, 1)
        self.bottleneck = ConvModule(2 * cin, cin, 1)

    def forward(self, feats, context):
        B, _, H, Wd = feats.shape
        q = self.query_project(feats).reshape(B, self.ch, -1).permute(0, 2, 1)  # B,HW,c
        k = self.key_project(context).reshape(B, self.ch, -1)                  # B,c,K
        v = self.value_project(context).reshape(B, self.ch, -1).permute(0, 2, 1)  # B,K,c
        sim = F.softmax(self.ch ** -0.5 * torch.matmul(q, k), dim=-1)
        ctx = torch.matmul(sim, v).permute(0, 2, 1).reshape(B, self.ch, H, Wd)
        return self.bottleneck(torch.cat([self.out_project(ctx), feats], 1))


class OCRHead(nn.Module):

    def __init__(self, c=15 * W, ch=512, num_classes=19):
        super().__init__()
        self.bottleneck = ConvModule(c, ch, 3)
        self.object_context_block = ObjectAttentionBlock(ch, 256)
        self.conv_seg = nn.Conv2d(ch, num_classes, 1)

    def forward(self, x, prev_logits):
        feats = self.bottleneck(x)
        B, C = feats.shape[:2]
        probs = F.softmax(prev_logits.flatten(2), dim=2)                           # B,K,HW (spatial softmax)
        context = torch.matmul(probs, feats.flatten(2).permute(0, 2, 1))            # B,K,C
        context = context.permute(0, 2, 1).unsqueeze(3)                             # B,C,K,1
        pen = self.object_context_block(feats, context)
        return self.conv_seg(pen), pen


class OCRNetHRNet(PretrainedSegmenter):
    def __init__(self, url=URL):
        super().__init__(infer_size=(1024, 2048))
        self.backbone = HRNet()
        self.decode_head = nn.ModuleList([FCNHead(), OCRHead()])
        sd = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False)
        self.load_state_dict(sd.get("state_dict", sd), strict=True)

    def forward_native(self, x):
        outs = self.backbone(x)
        cat = resize_concat(outs[4])
        soft = self.decode_head[0](cat)
        logits, pen = self.decode_head[1](cat, soft)
        feats = {"pen": pen, "mid": outs[3][2]}  # mid = stage-3 lowest-resolution branch (192 ch, stride 16)
        if self.lae:  # full multi-resolution representation after HRNet stages 2, 3, 4 (branches resized + concatenated)
            feats.update(d1=resize_concat(outs[2]), d2=resize_concat(outs[3]), d3=cat)
        return logits, feats
