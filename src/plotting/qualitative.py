"""Qualitative figure: image, ground truth, and the pixels whose true class is outside the class-wise prediction
set, before (clean calibration) and after the repair."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import style

# Cityscapes colours for the 19 training classes
CITYSCAPES = np.array([
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153), (250, 170, 30),
    (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142),
    (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32)], np.uint8)
MISS = np.array([227, 73, 72], np.uint8)  # style.RED

NAMES = {"acdc_night": "ACDC night", "acdc_fog": "ACDC fog", "acdc_rain": "ACDC rain", "acdc_snow": "ACDC snow",
         "bdd_val": "BDD100K", "mapillary_val": "Mapillary", "idd_val": "IDD",
         "cityscapes_c_brightness": "Cityscapes-C brightness", "cityscapes_c_contrast": "Cityscapes-C contrast",
         "cityscapes_c_defocus_blur": "Cityscapes-C defocus blur", "cityscapes_c_fog": "Cityscapes-C fog",
         "cityscapes_c_jpeg_compression": "Cityscapes-C JPEG"}


def colour_labels(gt):
    out = np.zeros(gt.shape + (3,), np.uint8)
    ok = gt < len(CITYSCAPES)
    out[ok] = CITYSCAPES[gt[ok]]
    return out


def miss_overlay(image, gt, miss):
    """Light grey image; missed pixels (true class outside the set) in the colour of their true class; unlabelled
    pixels dark."""
    g = image.mean(2, keepdims=True).repeat(3, 2)
    out = (0.25 * g + 0.75 * 240).astype(np.uint8)
    out[gt >= len(CITYSCAPES)] = (0.3 * g[gt >= len(CITYSCAPES)]).astype(np.uint8)
    out[miss] = CITYSCAPES[gt[miss]]
    return out


def qualitative(res: dict, path, class_names=None):
    style.apply()
    rows = res["rows"]
    k = res.get("focus_class")
    fig, axes = plt.subplots(len(rows), 4, figsize=(style.FULL, 1.13 * len(rows)))
    titles = ["Image", "Labels", "Missed, clean calibration", "Missed, after repair"]
    for r, row in enumerate(rows):
        lab = row["gt"] < len(CITYSCAPES)
        pct = lambda m: 100 * m[lab].mean()
        foc = (row["gt"] == k) if k is not None else None
        focus = (lambda m: f"; {class_names[k]} {100 * m[foc].mean():.0f}%") if (k is not None and class_names and foc.any()) \
            else (lambda m: "")
        panels = [row["image"], colour_labels(row["gt"]), miss_overlay(row["image"], row["gt"], row["miss_clean"]),
                  miss_overlay(row["image"], row["gt"], row["miss_repair"])]
        kind = "real shift" if row["kind"] == "real" else "synthetic"
        notes = [f"{NAMES.get(row['cond'], row['cond'])} ({kind}), error {100 * row['err']:.0f}%", "",
                 f"missed {pct(row['miss_clean']):.0f}%{focus(row['miss_clean'])}",
                 f"missed {pct(row['miss_repair']):.0f}%{focus(row['miss_repair'])}"]
        for c, (ax, im) in enumerate(zip(axes[r], panels)):
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(titles[c], fontsize=7.5)
            ax.text(0.0, -0.04, notes[c], transform=ax.transAxes, va="top", ha="left", fontsize=6, color=style.INK2)
    fig.subplots_adjust(wspace=0.04, hspace=0.3)
    fig.savefig(path)
    plt.close(fig)
