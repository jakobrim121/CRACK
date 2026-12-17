"""Read the WCTE active receiver list independently of particle or run number."""

from pathlib import Path

import numpy as np

from ._solver.detector_profile import normalize_ids


def load_active_pmts(path: str | Path, *, entry: int | None = None) -> np.ndarray:
    """Read a production ROOT configuration or an NPY or text list of WCTE IDs.

    Read this once per worker. An explicit entry selects a Configuration row,
    independent of the event index. Without one, all masks must agree. Install
    the optional root extra for ROOT, or pass the array directly to fit_hits.
    """
    path = Path(path)
    if path.suffix.lower() == ".root":
        try:
            import uproot
        except ImportError as exc:
            raise ImportError(
                "Install the optional root extra or provide the live ID array"
            ) from exc
        with uproot.open(path) as file:
            branch = file["Configuration"]["good_wcte_pmts"]
            if not branch.num_entries:
                raise ValueError("Empty Configuration.good_wcte_pmts branch")
            if entry is not None:
                if not 0 <= entry < branch.num_entries:
                    raise ValueError("Configuration row is outside the file")
                return normalize_ids(branch.array(entry_start=entry, entry_stop=entry + 1)[0])
            rows = branch.array()
            first = normalize_ids(rows[0])
            for row in rows[1:]:
                if not np.array_equal(normalize_ids(row), first):
                    raise ValueError(
                        "Multiple active PMT masks. Select a Configuration entry explicitly"
                    )
            return first
    if entry is not None:
        raise ValueError("entry applies only to a ROOT Configuration tree")
    if path.suffix.lower() == ".npy":
        return normalize_ids(np.load(path, allow_pickle=False))
    return normalize_ids(np.loadtxt(path, dtype=np.int64, ndmin=1))
