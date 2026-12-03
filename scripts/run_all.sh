#!/usr/bin/env bash
# Reproduce every paper number, figure and table from the stored model outputs (CPU only).
# Usage (from the repository root, environment in .env):
#   SIGNALS="<dir> <dir>" bash scripts/run_all.sh [workers]
# SIGNALS: folders with one sub-folder per model run (default: signals_dirs in configs/data.yaml).
# SS_SIGNALS: optional folder with the three Mapillary-trained runs (second source, section 7).
# SEV_SIGNALS / SS_SEV_SIGNALS: optional folders with the other corruption severities (Cityscapes / Mapillary models).
# DENSE: optional folder with the dense prediction maps of all 14 models (python -m scripts.collect --dense).
# GPU re-collection is separate: python -m scripts.collect (hours for all 14 models).
set -euo pipefail
W=${1:-8}
OUT=${CCU_OUTPUT_ROOT:-outputs}
SIG=()
if [ -n "${SIGNALS:-}" ]; then SIG=(--signals $SIGNALS); fi
python -m scripts.measure_coverage "${SIG[@]}" --workers "$W"
python -m scripts.explain_shift "${SIG[@]}" --workers "$W"
python -m scripts.repair --extras "${SIG[@]}" --workers "$W"
python -m scripts.repair_baselines "${SIG[@]}" --workers "$W"
python -m scripts.prior_equal_size "${SIG[@]}" --workers "$W"
python -m scripts.weighted_conformal "${SIG[@]}" --workers "$W"
python -m scripts.measure_coverage --alpha 0.05 "${SIG[@]}" --workers "$W"
python -m scripts.measure_coverage --alpha 0.2 "${SIG[@]}" --workers "$W"
python -m scripts.annotation_protocol --outputs "$OUT"
python -m scripts.recording_split "${SIG[@]}" --workers "$W"
python -m scripts.error_structure "${SIG[@]}" --workers "$W"
python -m scripts.label_mapping "${SIG[@]}" --workers "$W"
python -m scripts.pseudo_labels "${SIG[@]}" --workers "$W"
python -m scripts.bound_check "${SIG[@]}" --workers "$W"
python -m scripts.bound_check "${SIG[@]}" --workers "$W" --only image pixel --out "$OUT/bound_check_dense" \
  --runs bisenetv2_cityscapes_dense ddrnet_cityscapes_dense segformer_cityscapes_dense
if [ -n "${SEV_SIGNALS:-}" ]; then
  python -m scripts.measure_coverage "${SIG[@]}" --workers "$W" --severities 1 2 3 4 5 --severity-signals "$SEV_SIGNALS"
fi
if [ -n "${DENSE:-}" ]; then python -m scripts.region_consensus --dense "$DENSE" --workers "$W"; fi
if [ -n "${SS_SIGNALS:-}" ]; then
  CCU_CONFIG_DIR=configs/second_source python -m scripts.generality --signals "$SS_SIGNALS" --workers "$W" \
    --runs dlv3p_r50_mapillary_pretrained m2f_swin_l_mapillary_pretrained maskformer_r50_mapillary_pretrained \
    --out "$OUT/second_source"
  SS_RUNS="dlv3p_r50_mapillary_pretrained m2f_swin_l_mapillary_pretrained maskformer_r50_mapillary_pretrained"
  CCU_CONFIG_DIR=configs/second_source python -m scripts.recording_split --signals "$SS_SIGNALS" --runs $SS_RUNS \
    --workers "$W" --out "$OUT/second_source"
  if [ -n "${SS_SEV_SIGNALS:-}" ]; then
    CCU_CONFIG_DIR=configs/second_source python -m scripts.measure_coverage --signals "$SS_SIGNALS" --runs $SS_RUNS \
      --workers "$W" --severities 1 2 3 4 5 --severity-signals "$SS_SEV_SIGNALS" --out "$OUT/second_source"
  fi
fi
python -m scripts.make_figures --ours "$OUT" --out "$OUT/figures"
python -m scripts.make_tables --ours "$OUT" --out "$OUT/tables"
