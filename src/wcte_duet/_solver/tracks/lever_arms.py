"""Spatial support for an *additional* split in an existing beam group.
A directed chord of length s separates constant-opening cones by s sin(theta).
The ring separation at the vertex and the chord extent are separate tests.
"""

import numpy as np
from .ordered_choice import candidates
from ..ring_geometry import tubes
from functools import lru_cache


@lru_cache(1)
def pitch():
    return float(np.median(tubes()[2]))


def scale(note, h):
    xs = h["jumps"]
    angles = np.radians([x["opening"] for x in xs])
    depth = np.array([x["depth"] for x in xs])
    length = note["length"]
    extent = np.diff(np.r_[0.0, depth, length]) * np.sin(np.r_[angles, angles[-1]]) / pitch()
    rim = min(x["pitch"] for x in xs)
    return extent, rim


def plans(note, beam):
    opt = candidates(note, beam)
    z = {}
    if "direct" not in opt:
        return z
    for name in ["direct", "first", "resolved", "clear", "spaced", "previous", "safe"]:
        h = opt.get(name)
        if h is None:
            continue
        ext, rim = scale(note, h)
        proton = beam == "proton"
        if ext[0] < 1.0:
            continue
        z[name + "_head"] = name
        if ext.min() >= 1.0:
            z[name + "_both"] = name
        if proton:
            z[name + "_p"] = name
            if ext.min() >= 1.0:
                z[name + "_two_p"] = name
            if name == "direct":
                if ext.min() >= 2.0:
                    z["two_samples"] = name
                if rim >= 1.0:
                    z["full_rim"] = name
                if len(ext) == 2:
                    z["single_turn"] = name
    return z
