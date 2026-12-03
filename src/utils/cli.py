"""Common command-line options for the scripts."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--signals", nargs="+", default=None,
                    help="folders holding one sub-folder per model run (default: configs/data.yaml)")
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: the 14 models in configs/models.yaml)")
    ap.add_argument("--out", default=None, help="output folder (default: $CCU_OUTPUT_ROOT/<script>)")
    ap.add_argument("--workers", type=int, default=8)
    return ap


def resolve(args, name: str):
    from ..pipelines.common import find_runs
    signals = args.signals or config.load("data")["signals_dirs"]
    runs = find_runs(signals, args.runs)
    if not runs:
        raise SystemExit(f"no run folders found under {signals}")
    out = Path(args.out) if args.out else config.Paths.from_env().outputs / name
    out.mkdir(parents=True, exist_ok=True)
    return runs, out


def save(rows_per_run, out: Path, name: str) -> pd.DataFrame:
    df = pd.DataFrame([r for rows in rows_per_run for r in rows])
    df.to_csv(out / f"{name}.csv", index=False)
    print(f"wrote {out / f'{name}.csv'} ({len(df)} rows)")
    return df
