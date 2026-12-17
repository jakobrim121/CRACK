"""Charge transfer from the common unassigned column using causal return estimates."""

import numpy as np
from ..views.radiance_view import GAIN


def branches(note, values, q, B, grey):
    selected = {}
    k = np.maximum(1.0, np.rint(q / GAIN))
    for i, mode in enumerate(note["modes"]):
        v = values[:, i]
        top = np.clip(np.floor(v * k + 0.5) / k, 0.0, 1.0)
        selected[mode] = top
        if mode.endswith("_limited"):
            continue
        if mode in ["both", "energy", "assigned"]:
            selected[mode + "_mean"] = v
            selected[mode + "_high"] = top * (v >= 0.8)
            selected[mode + "_one"] = top * (k == 1)
    idx = note["modes"].index
    l, r = values[:, idx("both")], values[:, idx("energy")]
    a = values[:, idx("assigned")]
    lo = np.minimum.reduce([l, r, a])
    hi = np.maximum.reduce([l, r, a])
    joint = np.sqrt(l * r)
    selected["agree"] = np.where(lo > 0.5, np.floor(joint * k + 0.5) / k, 0.0)
    selected["early"] = np.where((lo > 0.5) & (B == 0.0) & (q < 1.5), 1.0, 0.0)
    selected["stable"] = np.where((lo > 0.5) & (hi - lo < 0.2), np.floor(joint * k + 0.5) / k, 0.0)
    return {n: grey * np.clip(u, 0.0, 1.0) for n, u in selected.items()}
