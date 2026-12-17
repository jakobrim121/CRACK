"""Rank optical alternatives with explicit displacement and electron checks."""

import numpy as np
from .ripple_rules import options as check


def rank(r):
    nuisance = min(
        [
            r[z + c + "_held"]
            for z in ("pe_", "")
            for c in ("gamma", "core", "tail", "straight", "cloud")
        ]
    )
    return min(nuisance, r["local_held"], r["gain_held"], r["pe_gain_held"])


def options(z, F, b, Y, ids, active):
    out = {}
    best = sorted(range(len(z["rows"])), key=lambda i: -rank(z["rows"][i]))
    for i in best:
        r = z["rows"][i]
        v = Y[:, 3 * i : 3 * i + 3]
        for mode, x in check(dict(r, runner=False), F, b, v, ids, active).items():
            if mode in (
                "ripple_primary",
                "ripple_verified",
                "ripple_protected",
                "ripple_local",
                "ripple_sharp",
                "ripple_sparse",
                "ripple_spatial_both",
                "ripple_area",
                "ripple_strong",
                "ripple_multi",
                "ripple_clear",
                "ripple_alone",
                "ripple_angular",
            ):
                out.setdefault(mode.replace("ripple_", "radial_"), x)
                if mode == "ripple_verified" and i == best[0]:
                    if rank(r) > np.log(19.0 * r["directions"]):
                        out["radial_penalty"] = x
                    if rank(r) > np.log(19.0):
                        out["radial_confident"] = x
                    if r["directions"] == 1 or rank(r) - rank(z["rows"][best[1]]) > np.log(19.0):
                        out["radial_unique"] = x
    return out
