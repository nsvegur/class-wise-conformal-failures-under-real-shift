
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.pretrained.base import PretrainedSegmenter

URL = ("https://download.openmmlab.com/mmsegmentation/v0.5/deeplabv3plus/deeplabv3plus_r101-d8_512x1024_80k_cityscapes/"
       "deeplabv3plus_r101-d8_512x1024_80k_cityscapes_20200606_114143-068fcfe9.pth")


class ConvModule(nn.Module):
    """conv (no bias) -> BN -> ReLU, mmcv naming (.conv, .bn)."""

    def __init__(self, cin, cout, k, dilation=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=dilation * (k // 2), dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = act

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.relu(x, inplace=True) if self.act else x


class DSConv(nn.Module):
    """mmcv DepthwiseSeparableConvModule: depthwise ConvModule + pointwise ConvModule."""

    def __init__(self, cin, cout, k, dilation=1):
        super().__init__()
        self.depthwise_conv = ConvModule(cin, cin, k, dilation=dilation, groups=cin)
        self.pointwise_conv = ConvModule(cin, cout, 1)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)  # pytorch style
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.downsample = downsample

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)), inplace=True)


class ResNetV1c(nn.Module):
    """Deep stem (3x conv3x3), strides (1,2,1,1), dilations (1,1,2,4), contract_dilation: the first block of a
    dilated stage uses dilation/2 (mmseg ResLayer)."""

    def __init__(self, depth=101):
        super().__init__()
        blocks = {50: (3, 4, 6, 3), 101: (3, 4, 23, 3)}[depth]
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        cin = 64
        for i, (n, s, d) in enumerate(zip(blocks, (1, 2, 1, 1), (1, 1, 2, 4))):
            planes = 64 * 2 ** i
            down = None
            if s != 1 or cin != planes * 4:
                down = nn.Sequential(nn.Conv2d(cin, planes * 4, 1, s, bias=False), nn.BatchNorm2d(planes * 4))
            layers = [Bottleneck(cin, planes, s, d // 2 if d > 1 else 1, down)]
            cin = planes * 4
            layers += [Bottleneck(cin, planes, 1, d) for _ in range(1, n)]
            setattr(self, f"layer{i + 1}", nn.Sequential(*layers))

    def forward(self, x):
        x = self.maxpool(self.stem(x))
        outs = []
        for i in range(1, 5):
            x = getattr(self, f"layer{i}")(x)
            outs.append(x)
        return outs


class DepthwiseSeparableASPPHead(nn.Module):

    def __init__(self, cin=2048, ch=512, dilations=(1, 12, 24, 36), c1_in=256, c1_ch=48, num_classes=19):
        super().__init__()
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvModule(cin, ch, 1))
        self.aspp_modules = nn.ModuleList([ConvModule(cin, ch, 1)] + [DSConv(cin, ch, 3, d) for d in dilations[1:]])
        self.bottleneck = ConvModule((len(dilations) + 1) * ch, ch, 3)
        self.c1_bottleneck = ConvModule(c1_in, c1_ch, 1)
        self.sep_bottleneck = nn.Sequential(DSConv(ch + c1_ch, ch, 3), DSConv(ch, ch, 3))
        self.conv_seg = nn.Conv2d(ch, num_classes, 1)

    def forward(self, feats):
        x = feats[3]
        pool = F.interpolate(self.image_pool(x), size=x.shape[2:], mode="bilinear", align_corners=False)
        out = self.bottleneck(torch.cat([pool] + [m(x) for m in self.aspp_modules], 1))
        c1 = self.c1_bottleneck(feats[0])
        out = F.interpolate(out, size=c1.shape[2:], mode="bilinear", align_corners=False)
        pen = self.sep_bottleneck(torch.cat([out, c1], 1))
        return self.conv_seg(pen), pen  # dropout is identity at test time


class DeepLabV3Plus(PretrainedSegmenter):
    def __init__(self, url=URL, depth=101):
        super().__init__(infer_size=(1024, 2048))
        self.backbone = ResNetV1c(depth)
        self.decode_head = DepthwiseSeparableASPPHead()
        sd = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False)
        sd = {k: v for k, v in sd.get("state_dict", sd).items() if not k.startswith("auxiliary_head")}
        self.load_state_dict(sd, strict=True)

    def forward_native(self, x):
        f = self.backbone(x)
        logits, pen = self.decode_head(f)
        feats = {"pen": pen, "mid": f[2]}
        if self.lae:  # ResNet layer1, layer2, layer4
            feats.update(d1=f[0], d2=f[1], d3=f[3])
        return logits, feats
