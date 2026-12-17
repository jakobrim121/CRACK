"""Read the incidence and emission distributions for surveyed receiver optics."""

from pathlib import Path
import numpy as np
from ..engine import initialize

initialize()


def load_kernel(p):
    rows = []
    for file in sorted(Path(p).glob("lickety-dome-[0-9]*.npz")):
        with np.load(file) as z:
            if not rows:
                metadata = [z[k] for k in ("points", "normal", "area", "module", "hardware")]
            rows.append(tuple(z[k] for k in ("ix", "acceptance", "time", "out_bin")))
    assert rows
    idx = np.concatenate([r[0] for r in rows])
    order = np.argsort(idx)
    np.testing.assert_array_equal(idx[order], np.arange(len(metadata[0])))
    return (*metadata, *[np.concatenate([r[j] for r in rows])[order] for j in (1, 2, 3)])
