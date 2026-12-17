"""EM checks on already proposed daughters. At most one removal per
event, preserving every beam fraction and the independent inclusive view.
"""

from .radiator_rules import decisions as accepted
import numpy as np


def decisions(r):
    t = np.log(19.0)
    base = accepted(r)
    site = "radiator_site" in base
    shape = "radiator_focus" in base
    strong = "radiator_shared" in base
    confirm = r["d"] > r["shift"] + 7.9883 and r["cosine"] > np.cos(0.15)

    def prefer(tag, z=t):
        return r[tag] > z and r[tag + "_held"] > 0.0

    power = prefer("inner_scale", 0.0) and prefer("outer_scale", 0.0) and prefer("contrast", 0.0)
    excess = prefer("beam_bright") and r["beam_bright_modules"] >= 2
    bright = prefer("facing") or prefer("surface") or prefer("upper")
    hard = r["upper_above"] > 0.05 and r["surface_sites"] >= 3
    local = prefer("blur") and prefer("blur_area", 0.0)
    global_support = prefer("diffuse") and prefer("diffuse_area", 0.0)
    diffuse = local and global_support
    stable = local and r["blur_electron"] < 0.0
    credible = abs(r["e_gain"] - 1.0) < 0.2 and r["energy"] <= r["assumed"] + 139.57039
    near = r["ec"] > 0.75 and r["ep"] > 0.5
    first = r["groups"] == 2
    useful = shape and credible and near
    proof = strong and confirm and credible
    texture = site and power and diffuse
    trial = dict(
        site=site,
        shape=shape,
        excess=strong and excess,
        hard=shape and hard,
        power=site and power,
        contrast=shape and power,
        area=site and local,
        absolute=bright and shape,
        loose=strong and bright,
        pe=site and excess,
        high=site and hard,
        diffuse=site and diffuse,
        blur=strong and local,
        flat=strong and stable,
        scale=strong and power,
        balance=useful and power,
        plausible=useful and diffuse,
        proof=proof,
        confirm=site and confirm,
        close=site and near and confirm,
        clear=shape and confirm and power,
        independent=site and local and power,
        texture=texture,
        sharp=site and confirm and diffuse,
        empty=strong and diffuse and power and credible,
        clean=useful and power and stable,
        prior=shape and confirm,
        covered=useful and stable,
        first=first and proof,
        single=first and stable and useful,
        pair=first and texture,
        split=not first and texture,
    )
    return {"fluence_" + name: min(r["raw_held"], r["full_held"]) for name, b in trial.items() if b}


def choose(rows):
    groups = {}
    for r in rows:
        for key, score in decisions(r).items():
            groups[key] = max(groups.get(key, (-np.inf, 0)), (score, r["j"]))
    return {key: j for key, (_, j) in groups.items()}
