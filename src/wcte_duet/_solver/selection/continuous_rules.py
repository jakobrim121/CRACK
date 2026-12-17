"""Merge only when the two fitted components can be ordered along
one continuous trajectory and the surveyed light permits no clear jump.
"""

import numpy as np


def tests(s, beam):
    t = s.get("absolute")
    if not t:
        return {}
    a, b = s, t
    # Require both optical priors to support a division into the two pieces.
    shape = min(a["shape"], b["shape"])
    low = min(a["rate"], b["rate"])
    high = max(a["rate"], b["rate"])
    fit = shape >= 0.75
    strict = shape >= 0.85
    adequate = max(b["deficit"], b["excess"]) <= 2.0
    calibrated = low >= 0.8 and high <= 1.2
    smoothed = max(a["ambient"], b["ambient"]) <= 0.1
    luminous = adequate and smoothed
    coherent = abs(a["at_depth"] - b["at_depth"]) < 7.9883
    side = max(x["at_pull"] for x in (a, b)) < 2.0
    scale = min(x["at_weak"] for x in (a, b)) >= -2.0
    near = max(abs(x["slope"]) for x in (a, b)) < 0.035

    def peak(key):
        return max(a[key], b[key])

    loss = peak("drop") < 0.0
    preferred = peak("global_bf") < 0.0
    quiet = max(peak("corner"), peak("at_drop")) < 0.0
    local = peak("local") < 0.0
    strong = peak("global_bf") < -np.log(9.0)
    clear = peak("global_bf") < -np.log(19.0)
    all_depth = peak("maximum") < 0.0
    light = fit and luminous and preferred
    stable = light and quiet and loss and side and scale
    aligned = fit and adequate and local and loss and coherent
    solid = stable and coherent and near
    guarded = solid and strict and calibrated
    options = dict(
        cover=fit and preferred,
        light=light,
        stable=stable,
        solid=solid,
        guarded=guarded,
        aligned=aligned,
        rate=light and calibrated,
        firm=light and strong,
        strict=light and clear,
        outside=aligned and all_depth,
        all=stable and all_depth,
        near=solid and strict,
        most=solid and strong,
        first=stable and strict,
        clean=light and near and quiet,
        depth=light and coherent and loss and local,
        absolute=b["shape"] >= 0.85
        and b["global_bf"] < -np.log(9.0)
        and b["corner"] < 0.0
        and b["drop"] < 0.0
        and adequate,
        conditional=a["shape"] >= 0.85
        and a["global_bf"] < -np.log(9.0)
        and a["corner"] < 0.0
        and a["drop"] < 0.0
        and calibrated,
        simple=fit and adequate and preferred and local,
        any=fit and b["global_bf"] < 0.0,
        relaxed=light and scale and local,
        uniform=fit and calibrated and quiet and all_depth and loss,
        angular=fit and adequate and max(peak("global_bf"), peak("impulse"), peak("corner")) < 0.0,
        joined=light and scale and local and loss and side,
        contrast=light and strong and loss and local,
    )
    for k in (
        "light",
        "stable",
        "solid",
        "firm",
        "simple",
        "contrast",
        "absolute",
        "joined",
        "guarded",
    ):
        options[beam + "_" + k] = options[k]
    return options


def choose(s, beam):
    keep = {}
    for z in s["rows"]:
        for mode, apply in tests(z, beam).items():
            if apply:
                rank = min(z["shape"], z["absolute"]["shape"])
                keep["blend_" + mode] = max(keep.get("blend_" + mode, (0.0, 0)), (rank, z["j"]))
    return {k: r[1] for k, r in keep.items()}


def merge(F, b, j):
    assert b and j and b != j and j < F.shape[1]
    G = F.copy()
    G[:, b] += G[:, j]
    G = np.delete(G, j, axis=1)
    assert G.min() >= -1.0e-8 and np.allclose(G.sum(1), 1.0, atol=1.0e-8, rtol=0.0)
    return G, b - int(b > j)
