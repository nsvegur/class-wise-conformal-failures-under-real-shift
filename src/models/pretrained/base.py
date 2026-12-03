
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_EPS = 1e-6


class PretrainedSegmenter(nn.Module):
    has_router = False
    output_kind = "logits"
    lae = False  # True: also return features at three depths (not used in the paper)
    # mask models whose official sliding-window protocol averages the semantic scores S (mmseg slide_inference):
    # forward_native returns S, the windows average S, and log S is taken after the averaging
    average_probs = False

    def __init__(self, infer_size=(1024, 2048), window=None, stride=None):
        super().__init__()
        self.infer_size = infer_size
        self.window, self.stride = window, stride  # sliding window (h, w) and horizontal stride, or None
        self.feats = {}

    def forward_native(self, x):
        """x: (B,3,h,w) normalised at native size -> (scores (B,C,h',w'), feats dict). Implemented per model."""
        raise NotImplementedError

    def _run(self, x):
        scores, feats = self.forward_native(x)
        scores = F.interpolate(scores, size=x.shape[2:], mode="bilinear", align_corners=False)
        return scores, feats

    def windows(self, H, W):
        """Window boxes (y, x) of size self.window at native size (H, W), in the order they are run.
        Default: windows span the full height and are evenly spaced horizontally, the first starting at 0 and the
        last ending at W (SegFormer, EoMT). Models with another official grid override this (SETR: mmseg 2-D grid)."""
        wh, ww = self.window #type: ignore
        assert wh == H, "windows span the full height"
        n = max(1, math.ceil((W - ww) / self.stride) + 1)
        starts = [round(i * (W - ww) / (n - 1)) for i in range(n)] if n > 1 else [0]
        return [(0, s) for s in starts]

    def _slide(self, x):
        """Sliding window over self.windows(); overlapping scores and features are averaged."""
        B, _, H, W = x.shape
        wh, ww = self.window #type: ignore
        acc, cnt, facc, fcnt = None, None, {}, {}
        for y0, x0 in self.windows(H, W):
            sc, fe = self._run(x[:, :, y0:y0 + wh, x0:x0 + ww])
            if acc is None:
                acc = x.new_zeros(B, sc.shape[1], H, W)
                cnt = x.new_zeros(1, 1, H, W)
            acc[:, :, y0:y0 + wh, x0:x0 + ww] += sc
            cnt[:, :, y0:y0 + wh, x0:x0 + ww] += 1 #type: ignore
            for k, f in fe.items():
                ry, rx = f.shape[2] / wh, f.shape[3] / ww  # feature rows / columns per input pixel
                fh, fw, fy, fx = round(H * ry), round(W * rx), round(y0 * ry), round(x0 * rx)
                if k not in facc:
                    facc[k] = f.new_zeros(B, f.shape[1], fh, fw)
                    fcnt[k] = f.new_zeros(1, 1, fh, fw)
                facc[k][:, :, fy:fy + f.shape[2], fx:fx + f.shape[3]] += f
                fcnt[k][:, :, fy:fy + f.shape[2], fx:fx + f.shape[3]] += 1
        return acc / cnt, {k: facc[k] / fcnt[k].clamp_min(1) for k in facc} #type: ignore

    def forward(self, x, return_analysis=False):
        H, W = x.shape[2:]
        xi = F.interpolate(x, size=self.infer_size, mode="bilinear", align_corners=False)
        scores, self.feats = self._slide(xi) if self.window else self._run(xi)
        if self.average_probs:
            scores = scores.clamp_min(MASK_EPS).log()
        logits = F.interpolate(scores, size=(H, W), mode="bilinear", align_corners=False)
        return (logits, None, None) if return_analysis else (logits, None)


def mask_semantic_scores(class_logits, mask_logits):
    """(B,Q,C+1), (B,Q,h,w) -> log semantic scores (B,C,h,w); the last class is 'no object' and is dropped."""
    s = torch.einsum("bqc,bqhw->bchw", class_logits.softmax(-1)[..., :-1], mask_logits.sigmoid())
    return s.clamp_min(MASK_EPS).log()
