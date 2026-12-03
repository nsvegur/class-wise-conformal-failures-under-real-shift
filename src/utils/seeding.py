"""Deterministic random generators. Seeds are derived from strings with CRC32, never from Python's salted hash()."""
import zlib

import numpy as np


def rng_for(*parts) -> np.random.Generator:
    """A generator seeded by the CRC32 of the parts joined with '_' (e.g. rng_for(run, cond, m))."""
    return np.random.default_rng(zlib.crc32("_".join(str(p) for p in parts).encode()))
