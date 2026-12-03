# Synthetic Corruptions Understate Class-Wise Conformal Failures under Real Shift

Code for the paper by Nagasai Vegur and Mohit Mahendra Bhasme (arXiv link to follow).

Class-wise conformal prediction gives each class its own coverage guarantee. The paper tests whether these guarantees
survive distribution shift in semantic segmentation, and finds that:

- Synthetic corruptions leave them nearly intact, while real shift (adverse weather, night, new cities and countries)
  breaks them, even at the same per-image error rate.
- Most of the loss comes from confusions that change with the new scene content, often whole regions given the wrong
  class.
- Calibrating on other real domains plus about 20 labelled target images restores class-wise coverage close to its
  target, at about the set size of an oracle calibrated on the target itself.
- The failure and the repair carry over to models trained on a second source (Mapillary Vistas) and to aerial
  land-cover images (OpenEarthMap).

## Layout

```
configs/        conditions, models, data paths and every setting behind the paper's numbers (paper.yaml);
                configs/second_source and configs/oem hold the same files for the other two settings
src/
  data/         dataset loaders, Cityscapes-C corruptions, condition list, loader for the stored pixels
  models/       the 14 Cityscapes models behind one interface (11 public checkpoints, 3 mixture-of-experts models
                trained by us), the Mapillary-trained models and the land-cover models
  inference/    the GPU step: sampled pixels, logits and confusion counts per condition
  conformal/    scores, marginal and class-wise conformal prediction, risk control, the repair, baselines, theory
  analysis/     matched comparison, class-mix vs confusion decomposition, confusion change, wrong regions
  evaluation/   class-wise coverage, set size, shortfall summaries, bootstrap intervals
  pipelines/    per-model analyses, one module per paper section
  plotting/     shared style, one function per figure
  utils/        configuration, seeding, command-line helpers
scripts/        entry points, roughly in paper order
tests/          unit tests on small synthetic data (CPU only)
```

## Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev          # exact versions from uv.lock (on Linux, PyTorch with CUDA 12.6)
cp .env.example .env         # then set the three paths
uv run python -m pytest      # unit tests, CPU only
```

## Data and models

`CCU_DATA_ROOT` should contain `cityscapes/`, `acdc/`, `bdd100k/`, `mapillary/`, `idd/` and `foggy_cityscapes/` in
their official layouts (and `oem/` for OpenEarthMap, or set `CCU_OEM_ROOT`). The loaders in `src/data/datasets/` map
every label set to the 19 Cityscapes classes. The public checkpoints download on first use.

The three mixture-of-experts models were trained by us. Their checkpoints, and those of the dense-gate variants used
in the appendix, are attached to the
[v1.0.0 release](https://github.com/nsvegur/class-wise-conformal-failures-under-real-shift/releases/tag/v1.0.0)
with their SHA-256 checksums. Put the `.pt` files in `CCU_CHECKPOINT_ROOT`; the code reads `<run>.pt` from there.
Each checkpoint also stores its training settings (`args`) and validation scores. The training code is not part of
this repository.

## How the code is organised

Only one step needs a GPU. `scripts/collect.py` runs each model over each condition and stores, for about 500
sampled labelled pixels per image, the label, the prediction and the logits, plus full-resolution confusion counts
per image (the format is described in `src/data/pixels.py`). For the 14 models this takes a few hours. Every other
script reads only these stored outputs, so the conformal analyses run on a laptop, without a GPU, and write CSV files
to `$CCU_OUTPUT_ROOT/<script>/`.

Run every command from the repository root. `bash scripts/run_all.sh` runs all CPU steps, then the figures and tables.

| Paper                          | What                                                                              | Command                                                                                                 |
| ------------------------------ | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| all                            | Collect model outputs (GPU)                                                       | `python -m scripts.collect`                                                                             |
| appendix                       | Other corruption severities, full resolution, dense prediction maps (GPU)         | `python -m scripts.collect --severities 1 2 4 5 --out DIR`, `--size 1024 2048 --out DIR`, `--dense DIR` |
| Section 4, Fig. 1a, 3, 8       | Class-wise coverage, matched comparison, no-shift check                           | `python -m scripts.measure_coverage`                                                                    |
| Section 4, appendix            | Matched comparison with bootstrap intervals                                       | `python -m scripts.matched_bootstrap`                                                                   |
| Section 4, Fig. 2              | Qualitative figure (GPU, minutes)                                                 | `python -m scripts.qualitative --signals DIR`                                                           |
| Section 5, Fig. 4–6, Table 5   | Decomposition, class-level share of error, confusion change, wrong regions        | `python -m scripts.explain_shift`                                                                       |
| Section 6, Fig. 1b, 7, Table 1 | The repair and its baselines, pixel and image level                               | `python -m scripts.repair --extras`                                                                     |
| Section 6                      | Repair with the target's whole dataset left out of the prior                      | `python -m scripts.repair --dataset-out`                                                                |
| Section 6, appendix            | Randomised APS / RAPS, synthetic-powered inference, gap-adjusted repair           | `python -m scripts.repair_baselines`                                                                    |
| Section 6                      | Weighted conformal prediction (no labels)                                         | `python -m scripts.weighted_conformal`                                                                  |
| Section 6, appendix            | How tight the bound is; how often the label budget binds                          | `python -m scripts.bound_check`                                                                         |
| Section 7                      | Labelling protocol (ACDC vs remapped labels)                                      | `python -m scripts.annotation_protocol`                                                                 |
| Section 7                      | Labelled and test images from different recordings                                | `python -m scripts.recording_split`                                                                     |
| Section 7                      | All corruption severities pooled                                                  | `python -m scripts.measure_coverage --severities 1 2 3 4 5 --severity-signals DIR`                      |
| Section 7                      | Coverage levels 80% and 95%                                                       | `measure_coverage` and `repair` with `--alpha 0.2` or `--alpha 0.05`                                    |
| Section 7                      | Second source (Mapillary-trained models)                                          | see below                                                                                               |
| Section 7                      | Land cover (OpenEarthMap)                                                         | see below                                                                                               |
| appendix                       | Clean or synthetic prior at equal set size                                        | `python -m scripts.prior_equal_size`                                                                    |
| appendix                       | Scene x corruption, class mix oracle, clean error models, errors shared by models | `python -m scripts.error_structure`                                                                     |
| appendix                       | Ambiguous Mapillary classes                                                       | `python -m scripts.label_mapping`                                                                       |
| appendix                       | Wrong regions shared by most models                                               | `python -m scripts.region_consensus --dense DIR`                                                        |
| appendix                       | Wrong-region share under other segment definitions                                | `python -m scripts.region_sensitivity --dense DIR`                                                      |
| appendix                       | Pseudo-labels from the other models                                               | `python -m scripts.pseudo_labels`                                                                       |
|                                | Figures and tables                                                                | `python -m scripts.make_figures`, `python -m scripts.make_tables`                                       |

Every script takes `--signals DIR ...` (folders holding one sub-folder per model run), `--runs`, `--out` and
`--workers`; `--help` lists the rest.

### Second source and land cover

The same pipelines run on other configuration sets, selected with `CCU_CONFIG_DIR`:

```bash
# models trained on Mapillary Vistas
python -m scripts.collect_second_source --model m2f_swin_l          # also maskformer_r50, dlv3p_r50 (GPU)
CCU_CONFIG_DIR=configs/second_source python -m scripts.generality --signals DIR \
    --runs dlv3p_r50_mapillary_pretrained m2f_swin_l_mapillary_pretrained maskformer_r50_mapillary_pretrained

# OpenEarthMap: split, train the four models, collect (GPU), then the section 4 and 6 scripts
python -m scripts.landcover split
python -m scripts.landcover train segformer_b2
python -m scripts.landcover collect segformer_b2
CCU_CONFIG_DIR=configs/oem CCU_OUTPUT_ROOT=outputs/oem python -m scripts.repair
```

For the second source, the outputs keep the role names of the main configuration: `mapillary_val` is Cityscapes and
`cityscapes_c_*` is Mapillary with the Cityscapes-C corruptions. `CCU_EXCLUDE_CLASSES=0` leaves bareland out of
the land-cover summaries.

## Reproducibility

Random generators are seeded from CRC32 hashes of the run, condition, budget and draw names
(`src/utils/seeding.py`), never from Python's salted `hash()`, so every analysis gives the same numbers on every run.
The settings behind each number are in `configs/paper.yaml`.

Known differences from the paper's runs, none large enough to change a reported number:

- Gaussian and shot noise draw from numpy's global generator. The paper's extra collections (other severities, full
  resolution) ran with two data-loader workers, so rerunning them reproduces every condition except these two.
- The covariate-reweighting comparator in `pseudo_labels` fits a logistic regression whose result can differ by up to
  0.3 points. The pseudo-label numbers themselves are unaffected.
- `measure_coverage --severities` can differ by up to 0.02 points per draw in the synthetic pool's coverage. Model
  means agree to 0.01.

## Questions

If something does not run, or a number does not match the paper, please open an issue.

## License

MIT, see `LICENSE`.

## Citation

```bibtex
@article{vegur2026synthetic,
  title  = {Synthetic Corruptions Understate Class-Wise Conformal Failures under Real Shift},
  author = {Vegur, Nagasai and Bhasme, Mohit Mahendra},
  year   = {2026}
}
```
