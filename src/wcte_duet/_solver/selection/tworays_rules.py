"""A successful neutral-pion interpretation can remove at most one
hadron from the pure view. Inclusive light and the beam column are fixed.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .radiator_rules import remove as remove


def choices(r):
    t = np.log(19.0)

    def good(k, minimum=t):
        return r[k] > minimum and r[k + "_held"] > 0.0

    separate = (
        r["sites"] >= minimum_pmts()
        and r["independent"] >= minimum_pmts()
        and r["second_groups"] >= 3
    )
    enough = r["dice"] > 0.5 and r["dice"] > r["other"] and r["covered"] > 0.5 and r["shared"] > 0.5
    both = good("first") and good("second") and good("single")
    prefer = good("joint") and good("pulse")
    checks = separate and enough and both and prefer
    if not checks:
        return {}
    core = good("area", 0.0) and good("mark", 0.0)
    sharp = good("local", 0.0) and core
    suitable = r["energy"] <= r["max_energy"]
    # Profile uncertainty is conditional and includes pulse noise. Use
    # both a direct fractional comparison and the competing free solution.
    scale = abs(np.log(r["mass_scale"])) < np.log(1.25)
    few = r["free"] > -t
    clear = r["shape"] > t
    match = r["dice"] > r["had_dice"]
    exact = r["dice"] > 0.75 and r["other"] < 0.25
    robust = r["joint_pull"] > 1.645 and r["pulse_pull"] > 1.645
    displaced = r["d1"] > 7.9883 and r["d2"] > 7.9883
    bright = r["independent"] >= 30.0 and r["second_groups"] >= 4
    near = abs(r["offset"]) < 2.0 * 7.9883
    one = r["groups"] == 2
    preferred = clear and core and scale
    area = clear and sharp
    share = clear and match
    best = area and scale and suitable
    table = dict(
        pair=True,
        core=core,
        shared=share,
        shape=clear,
        local=sharp,
        area=area,
        confirmed=preferred,
        free=core and few,
        exact=exact and area,
        mass=scale and suitable,
        robust=robust and sharp,
        strong=robust and area,
        direct=preferred and suitable,
        bright=bright and preferred,
        budget=best,
        together=best and match,
        distinct=displaced and preferred,
        close=near and preferred,
        displaced=displaced and area,
        first=one and preferred,
        multi=not one and preferred,
        bounded=core and suitable and scale,
        along=sharp and scale,
        stable=sharp and few and scale,
        genuine=core and suitable and scale and displaced,
        short=displaced and exact and shape_test(r),
        single=one and best,
        double=one and area,
        weight=bright and core and scale and suitable,
        simple=scale and one,
        feasible=one and scale and sharp and suitable and exact,
    )
    return {"tworays_" + k: min(r["joint_held"], r["pulse_held"]) for k, v in table.items() if v}


def shape_test(r):
    return r["axis_agreement"] > np.cos(0.15)


def choose(rows):
    groups = {}
    for r in rows:
        for key, score in choices(r).items():
            groups[key] = max(groups.get(key, (-np.inf, 0)), (score, r["j"]))
    return {key: j for key, (_, j) in groups.items()}
