"""Shared helpers for the per-model pipelines: run discovery, loading a model's conditions, parallel map."""
from __future__ import annotations

import os
from multiprocessing import Pool
from pathlib import Path

from ..data.pixels import Pixels, concat, load_pixels
from ..utils import config


def find_runs(signals_dirs: list[str | Path], runs: list[str] | None = None) -> list[Path]:
    """Run folders for the configured models (or the given run names) found under the signals folders."""
    want = runs or config.model_runs()
    found = {}
    for sd in signals_dirs:
        for r in want:
            p = Path(sd) / r
            if p.is_dir() and r not in found:
                found[r] = p
    return [found[r] for r in want if r in found]


def load_many(run_dir, conds) -> dict[str, Pixels | None]:
    return {c: load_pixels(run_dir, c) for c in conds}


def load_pooled(run_dir, conds) -> Pixels | None:
    parts = [x for x in (load_pixels(run_dir, c) for c in conds) if x is not None]
    return concat(parts) if parts else None


def load_pooled_from(run_dirs: list, conds) -> Pixels | None:
    """Like load_pooled, but each condition is read from the first of several folders that holds it (for example the
    run folder and a folder with the extra corruption severities)."""
    parts = []
    for c in conds:
        x = next((y for y in (load_pixels(d, c) for d in run_dirs) if y is not None), None)
        if x is not None:
            parts.append(x)
    return concat(parts) if parts else None


def with_severities(conds: list[str], severities: list[int], default: int = 3) -> list[str]:
    """Condition names at several corruption severities, severity-major (<cond> at the default, <cond>_s<k> else)."""
    return [c if k == default else f"{c}_s{k}" for k in severities for c in conds]


def parallel(fn, args: list, workers: int):
    if workers <= 1:
        return [fn(*a) for a in args]
    with Pool(workers) as p:
        return p.starmap(fn, args)


def run_name(run_dir) -> str:
    return os.path.basename(str(run_dir).rstrip("/"))
