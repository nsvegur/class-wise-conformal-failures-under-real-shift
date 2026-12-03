"""Appendix "Label mapping and shared errors": is the class-level error on Mapillary an artefact of mapping its 65
classes to the 19 Cityscapes classes?

Several Mapillary classes are merged into one Cityscapes class with a judgement call (bike lane, service lane and
crosswalk become road; curb and curb cut become sidewalk; utility pole becomes pole; markings become road). Their
pixels are removed and eta^2 (share of the error variance explained by the predicted class) is recomputed.

Step 1 (needs the Mapillary dataset): native_classes() reads the native Mapillary class of every stored pixel (the
sampled pixels are the same for every model). Step 2 (no data): ambiguous_eta2() for each model.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from ..data.pixels import K, _stem
from .common import run_name

AMBIGUOUS = ["construction--flat--bike-lane", "construction--flat--service-lane", "construction--flat--crosswalk-plain",
             "marking--crosswalk-zebra", "marking--general", "construction--flat--curb-cut", "construction--barrier--curb",
             "object--support--utility-pole"]
COND = "mapillary_val"


def native_classes(ref_run_dir, size=(512, 1024), max_n=600) -> dict:
    """Native class index of every stored pixel of mapillary_val, and the native class names."""
    from ..data.datasets.mapillary import DATA_ROOT, Mapillary
    with open(os.path.join(DATA_ROOT, "config.json")) as f:
        names = [c["name"] for c in json.load(f)["labels"]]
    z = np.load(f"{ref_run_dir}/{_stem(COND)}.npz")
    img, row, col = z["img"].astype(int), z["row"].astype(int), z["col"].astype(int)
    ds = Mapillary("validation", size=size, max_n=max_n)
    nat = np.full(len(img), -1)
    for i in np.unique(img):
        lbl = np.array(Image.open(ds.pairs[i][1]).resize((size[1], size[0]), Image.Resampling.NEAREST))
        s = img == i
        nat[s] = lbl[row[s], col[s]]
    return dict(native=nat, names=np.array(names), img=img, row=row, col=col)


def _eta2(g, e):
    v = e.var()
    if v == 0 or len(e) == 0:
        return np.nan
    n, s = np.bincount(g, minlength=K), np.bincount(g, weights=e, minlength=K)
    return float((n * (s / np.maximum(n, 1) - e.mean()) ** 2).sum() / len(e) / v)


def ambiguous_eta2(run_dir, native: dict) -> list[dict]:
    z = np.load(f"{run_dir}/{_stem(COND)}.npz")
    if not all(np.array_equal(z[k], native[k]) for k in ("img", "row", "col")):
        raise ValueError(f"{run_name(run_dir)}: stored pixels differ from the native-label file")
    gt, pred = z["gt"].astype(int), z["pred"].astype(int)
    v = (gt < K) & (pred < K)
    amb = np.isin(native["names"][native["native"]], AMBIGUOUS) & (native["native"] >= 0)
    e = pred != gt
    return [dict(run=run_name(run_dir), err=e[v].mean(), amb_px_share=amb[v].mean(),
                 amb_err_share=(amb & e & v).sum() / max((e & v).sum(), 1),
                 eta2_all=_eta2(pred[v], e[v].astype(float)), eta2_without=_eta2(pred[v & ~amb], e[v & ~amb].astype(float)))]
