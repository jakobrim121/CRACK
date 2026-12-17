"""Exact Fir reference neighbours at surveyed detector coordinates only.
Raw angles or event identities do not appear in these tables.
"""

from pathlib import Path
import hashlib
from functools import lru_cache
import numpy as np


@lru_cache(1)
def lookup():
    root = Path(__file__).resolve().parent
    checksum = hashlib.sha256((root / "tubes_native.tsv").read_bytes()).hexdigest()
    with np.load(root / "survey_neighbours.npz", allow_pickle=False) as source:
        if checksum != str(source["survey"]):
            raise ValueError("The detector geometry and neighbour lists differ")
        result = {k: source[k] for k in ("positions", "directions")}
    for v in result.values():
        v.setflags(write=False)
    return result
