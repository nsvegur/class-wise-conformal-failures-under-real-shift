"""End-to-end smoke test: write small fake run folders in the format of src/data/pixels.py and run the main pipelines on them."""
import numpy as np
import pytest

from src.data.pixels import K
from src.utils import config


def _write(run_dir, cond, n_img, shift, rng):
    px = 60
    img = np.repeat(np.arange(n_img), px)
    gt = rng.integers(0, K, len(img))
    logits = rng.normal(0, 1, (len(img), K)).astype(np.float32)
    logits[np.arange(len(img)), gt] += 3.0 - shift * (gt % 3 == 0)
    pred = logits.argmax(1)
    counts = np.zeros((n_img, K, K), np.int64)
    np.add.at(counts, (img, gt, pred), 1)
    np.savez(run_dir / f"{cond}.npz", gt=gt, pred=pred, img=img, msp=np.zeros(len(img)))
    np.savez(run_dir / f"{cond}_probs.npz", logits=logits, scored=np.ones(len(img), bool), counts=counts,
             pred_agreement=1.0)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("signals") / "fake_run"
    d.mkdir()
    rng = np.random.default_rng(0)
    C = config.conditions()
    _write(d, C["source"], 60, 0.0, rng)
    _write(d, C["no_shift_control"], 60, 0.0, rng)
    for c in C["natural"]:
        _write(d, c, 50, 2.0, rng)
    for c in C["synthetic"] + C["noise"]:
        _write(d, c, 30, 0.5, rng)
    return d


def test_coverage(run_dir):
    from src.pipelines.coverage import class_coverage_table, matched_coverage_loss
    assert len(class_coverage_table(run_dir, 0.1, 20)) > 0
    rows = matched_coverage_loss(run_dir, 0.1, 3, 0.05, 20)
    assert any("gap" in r for r in rows)


def test_explain(run_dir):
    from src.pipelines.explain import class_mix_vs_confusion, confusion_map, matched_eta2
    assert len(matched_eta2(run_dir, 3, 0.05)) == 7
    assert len(class_mix_vs_confusion(run_dir, 20)) > 0
    assert len(confusion_map(run_dir)) > 0


def test_repair(run_dir):
    import pandas as pd
    from src.pipelines.repair import image_repair, pixel_repair
    df = pd.DataFrame(pixel_repair(run_dir, 0.1, [5, 20], 2, [25], [10, 25, 100], 20, extras=True))
    assert {"src", "repair_cv", "han_pac", "temp", "aps_repair", "oracle"} <= set(df.method)
    nat = df[df.cond != "cs_ref_val"].groupby("method").mean_under.mean()
    assert nat["repair_cv"] < nat["src"]
    assert len(image_repair(run_dir, 0.1, [5], 2, 20, 5, 5)) > 0


def test_validity(run_dir):
    import pandas as pd
    from src.pipelines.validity import no_shift_validity
    cls, split = no_shift_validity(run_dir, 0.1, 5, 20, 5, 5)
    split = pd.DataFrame(split)
    assert len(split) == 6 and (split.split == -1).sum() == 1  # 5 random splits + the fixed split
    cls = pd.DataFrame(cls)
    assert set(cls.level) == {"pix", "img"} and {"mean", "p05", "p95", "fixed"} <= set(cls.columns)
