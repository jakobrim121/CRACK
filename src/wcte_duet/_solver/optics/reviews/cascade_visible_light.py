"""Load the material table used for calculating visible cascade light."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def material_table():
    path = Path(__file__).with_name("electron_cascade_table_v1.npz")
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[k] for k in ("energies", "angles", "emission", "shifts"))
