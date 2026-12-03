"""Configuration: YAML files in configs/ plus paths from the environment (CCU_* variables, optionally from .env)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
# CCU_CONFIG_DIR selects another configuration set (e.g. configs/oem for the land-cover domain); default configs/.
CONFIG_DIR = Path(os.environ.get("CCU_CONFIG_DIR", ROOT / "configs"))
_VAR = re.compile(r"\$\{(\w+)\}")


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _expand(x):
    if isinstance(x, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(0)), x)
    if isinstance(x, list):
        return [_expand(v) for v in x]
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    return x


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """Load configs/<name>.yaml with ${VAR} expanded from the environment."""
    _load_dotenv()
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        return _expand(yaml.safe_load(f))


@dataclass(frozen=True)
class Paths:
    data: Path
    outputs: Path
    checkpoints: Path

    @staticmethod
    def from_env() -> "Paths":
        _load_dotenv()
        get = lambda k, d: Path(os.environ.get(k, d)).expanduser()
        return Paths(get("CCU_DATA_ROOT", ROOT / "data"), get("CCU_OUTPUT_ROOT", ROOT / "outputs"),
                     get("CCU_CHECKPOINT_ROOT", ROOT / "checkpoints"))


def conditions() -> dict:
    return load("conditions")


def paper() -> dict:
    return load("paper")


def models() -> list[dict]:
    return load("models")["models"]


def model_runs(family: str | None = None) -> list[str]:
    return [m["run"] for m in models() if family is None or m["family"] == family]


def short_name(run: str) -> str:
    for m in models():
        if m["run"] == run:
            return m["name"]
    return run
