"""Qualitative figure (one model, images chosen by a fixed rule; see src/pipelines/qualitative.py).

    python -m scripts.qualitative --run segformer_b5_cityscapes_pretrained --signals DIR [--out DIR]   (GPU, minutes)
    python -m scripts.qualitative --plot-only --out DIR                                                  (redraw)
"""
import argparse
import pickle
from pathlib import Path

from src.plotting.qualitative import qualitative as draw
from src.utils import config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="segformer_b5_cityscapes_pretrained")
    ap.add_argument("--signals", type=Path, default=None, help="folder with one sub-folder per run")
    ap.add_argument("--natural", nargs="+", default=["acdc_rain", "bdd_val"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    out = a.out or config.Paths.from_env().outputs / "qualitative"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "qualitative.pkl"
    if not a.plot_only:
        from src.pipelines.qualitative import qualitative
        res = qualitative(a.run, a.signals, tuple(a.natural))
        pickle.dump(res, open(f, "wb"))
        print("focus class:", config.conditions()["class_names"][res["focus_class"]])
        for r in res["rows"]:
            print(f"{r['cond']} image {r['index']}: error {r['err']:.3f}, missed {r['miss_clean'][r['gt'] < 19].mean():.3f}"
                  f" -> {r['miss_repair'][r['gt'] < 19].mean():.3f}")
    draw(pickle.load(open(f, "rb")), out / "fig7_qualitative.pdf", config.conditions()["class_names"])
    print(f"wrote {out / 'fig7_qualitative.pdf'}")


if __name__ == "__main__":
    main()
