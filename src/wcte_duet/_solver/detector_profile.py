"""Select a geometry and live channels before compiling any optical kernels.

The measured detector has one physical survey. A readout mask changes which
receivers can see light, while even an unpowered dome still intercepts photons.
The solver caches geometry-dependent quantities for the life of a worker.
"""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from ..integrity import verified_path

_ROOT = Path(__file__).resolve().parent
_active: str | None = None
_channels: np.ndarray | None = None


@lru_cache(maxsize=1)
def _survey():
    with np.load(verified_path("wcte_survey.npz"), allow_pickle=False) as source:
        return dict(source)


def normalize_ids(values) -> np.ndarray:
    """Return an immutable ordered set of valid physical channel numbers."""
    ids = np.asarray(values)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
        raise ValueError("active_pmt_ids must be a nonempty vector of integer WCTE channel IDs")
    known = _survey()["pmt_ids"]
    if np.any(ids < 0) or np.any(ids > known[-1]):
        raise ValueError("active_pmt_ids includes a channel outside the WCTE survey")
    ids = np.sort(ids.astype(np.int64))
    if np.any(ids[1:] == ids[:-1]):
        raise ValueError("Duplicate entry in active_pmt_ids")
    missing = np.setdiff1d(ids, known, assume_unique=True)
    if missing.size:
        raise ValueError(f"Unknown WCTE channel IDs in active_pmt_ids: {missing[:8].tolist()}")
    ids.setflags(write=False)
    return ids


def select(profile: str, active_pmt_ids=None) -> None:
    """Pin the survey and channel mask. Never infer a live mask from event hits."""
    global _active, _channels
    if os.environ.get("WCTE_SURVEY"):
        raise RuntimeError("Clear WCTE_SURVEY and pass active_pmt_ids for measured data")
    if profile == "simulation":
        if active_pmt_ids is not None:
            raise ValueError("A measured active_pmt_ids list requires detector='wcte'")
        ids = None
    elif profile == "wcte":
        if active_pmt_ids is None:
            raise ValueError(
                "Supply active_pmt_ids from Configuration.good_wcte_pmts for WCTE data"
            )
        ids = normalize_ids(active_pmt_ids)
    else:
        raise ValueError("Choose detector='simulation' or 'wcte' with active_pmt_ids")
    if _active is not None:
        if _active != profile or not np.array_equal(ids, _channels):
            raise RuntimeError("Start a fresh Python process to change survey or active PMT mask")
        return
    _active, _channels = profile, ids


def is_data() -> bool:
    return _active == "wcte"


def active_ids() -> np.ndarray | None:
    """Expose a read-only view of the effective hardware mask for the saved fit."""
    return None if _channels is None else _channels.view()


def fingerprint() -> str:
    """Scope compiled geometry constants to the measured survey and mask."""
    digest = sha256((_ROOT / "wcte_survey.npz").read_bytes())
    digest.update(_channels.astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def geometry():
    """Return selected face positions in mm and all physical dome centres."""
    data = _survey()
    rows = np.searchsorted(data["pmt_ids"], _channels)
    return (
        _channels,
        data["positions_mm"][rows],
        data["inward_normals"][rows],
        data["module_slots"],
        data["module_centers_mm"],
    )


def tubes() -> np.ndarray:
    """Return native order and the internal beam frame in cm for the path solver."""
    if not is_data():
        return np.loadtxt(_ROOT / "tubes_native.tsv")
    table = _survey()["native"]
    ids = (100 * table[:, 1] + table[:, 2] - 1).astype(int)
    return table[np.isin(ids, _channels)]


def return_grid():
    """Index the surveyed dome response by live tubes and their live modules."""
    slots, mod = np.unique(_channels // 100, return_inverse=True)
    with np.load(verified_path("wcte_returns.npz"), allow_pickle=False) as field:
        rows = np.searchsorted(field["ids"], _channels)
        columns = np.searchsorted(field["slots"], slots)
        if not np.array_equal(field["ids"][rows], _channels) or not np.array_equal(
            field["slots"][columns], slots
        ):
            raise ValueError("Return table and PMT survey disagree")
        grid = field["K"][rows[:, None], columns]
    return _channels, mod, np.ascontiguousarray(grid)


def initialize_engine():
    from .optics.engine import initialize

    initialize()
