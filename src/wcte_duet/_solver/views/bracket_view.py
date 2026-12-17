"""Conditional path integral for multiple Coulomb scattering and one hard kick.
No event metadata. Depth and the water stopping range come from the tagged light.
The inference is a small-angle approximation, without learned parameters.
"""

import numpy as np


def split(F, b, left):
    assert b and np.min(left) >= -1.0e-10 and np.min(F[:, b] - left) >= -1.0e-10
    A = np.column_stack((F, F[:, b] - left))
    A[:, b] = left
    assert np.allclose(A.sum(1), 1.0, atol=1.0e-9, rtol=0)
    return A


def tests(v):
    if not v:
        return {}
    strong = v["evidence"] > np.log(19.0)
    bracket = v["bracketed"]
    local = v["odds"] > 0.0
    cm = v["optical_margin"] >= 1.0
    ok = v["inside"] and v["min_pull"] >= -2 and v["max_pull"] <= 2.0
    pitch = v["pitch"] >= 1.0
    coarse = v["pitch"] >= 0.5
    # Missing direct light is evidence against a continuous proton. An
    # upward excursion could also contain indirect light or other particles.
    floor = strong and bracket and cm and v["inside"] and v["min_pull"] >= -2.0
    return dict(
        floorF=floor,
        resolvedF=floor and pitch,
        bracketF=strong and bracket,
        spacingF=strong and bracket and pitch,
        localF=strong and bracket and local,
        halfF=strong and bracket and coarse,
        centerF=strong and cm,
        extentF=strong and cm and bracket,
        yieldF=strong and ok,
        physicalF=strong and bracket and ok,
        interiorF=strong and bracket and v["inside"],
        volumeF=strong and bracket and v["inside"] and cm,
    )
