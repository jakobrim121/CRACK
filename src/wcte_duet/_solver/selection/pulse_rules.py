"""Separate the decision to split a beam from its capped evaluation weight.
A missing sector can be visible in total light even if the truncated count at
full PMTs has essentially no contrast. Use the measured PE before truncation.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks.lever_arms import scale


def choose(gap, ordered):
    plans = {}
    t = gap.get("candidate") if gap else None
    odds = np.log(19.0)
    if (
        t
        and gap.get("valid")
        and t["inside"] >= 1.0
        and t["sites"] >= minimum_pmts()
        and t["pull"] >= -2.0
    ):
        if t["pitch"] >= 0.5 and t["evidence"] > 0.0:
            gate = min(t["held"], t["own"]) > 0.0
            dark = min(t["dark"], t["unlit"]) > 0.0
            lit = min(t["lit"], t["bright"]) > 0.0
            safe = gate and t["minimum"] > 0.0
            signal = t["amplitude"] > odds
            v = dict(
                dipole=dark and lit and t["minimum"] > 0.0,
                optical=gate,
                arc=safe,
                peaked=gate and signal,
                shape=gate and lit and dark,
                dim=dark and gate,
                dense=lit and gate,
                balanced=safe and dark and lit,
                hard=gate and t["evidence"] > odds,
                illuminated=lit,
                local=dark and lit,
                dark=dark,
                full=safe and t["pitch"] >= 1.0,
                extrapolate=safe and t["whole"] > odds,
            )
            for name, ok in v.items():
                if ok:
                    plans["gap_" + name] = "gap"
    if ordered and ordered.get("fits"):
        fits = []
        for z in ordered["fits"]:
            extent, pitch = scale(ordered, z)
            if min(z["sites"]) < minimum_pmts() or z["minpull"] < -2.0 or z["bf"] <= 0.0:
                continue
            if min(z["whole"], z["independent"]) <= 0.0 or extent.min() < 1.0 or pitch < 0.5:
                continue
            fits.append(z)
        if fits:
            winner = max(fits, key=lambda z: z["bf"] - odds * (z["order"] - 1))
            pos = winner["start"]
            plans["old_open"] = pos
            if winner["bf"] > odds:
                plans["old_held"] = pos
            if winner["order"] == 1:
                plans["old_single"] = pos
            if t and valid_location(winner, t):
                plans["shared"] = pos
                if "gap_optical" in plans:
                    plans["consistent"] = pos
                    plans["common"] = "gap"
                    if "gap_dipole" in plans:
                        plans["overlap"] = "gap"
    for a, b, label in [
        ("gap_dipole", "old_held", "narrow"),
        ("gap_balanced", "old_open", "wide"),
        ("gap_arc", "old_held", "smooth"),
        ("gap_dipole", "old_open", "both"),
        ("gap_optical", "old_open", "either"),
    ]:
        if a in plans or b in plans:
            plans[label] = plans.get(a, plans.get(b))
    return plans


def valid_location(a, b):
    # Require two independently seeded positions to agree within an 8 cm sampling interval.
    return abs(a["early"] - b["depth"]) <= 7.9883
