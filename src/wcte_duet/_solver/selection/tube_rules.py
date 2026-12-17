"""Statistical and geometric checks after active-area cone search."""

from .circle_rules import attach
import numpy as np


def options(r, F, b, Y, ids):
    t = np.log(19.0)
    cost = 2.0 * np.log(max(2.0, r["observed"]))
    enough = (
        r["qualify"] > 0.95 and r["held_sites"] >= 6.0 and r["modules"] >= 4 and r["sectors"] >= 4
    )
    area = enough and r["gain"] > cost and r["gain_held"] > t
    signal = area and r["gain"] > cost + t and r["gain_pull"] >= 1.645
    near = r["complete"] < 0.55 and r["deviation"] < 0.5 and abs(r["time"]) < 1.0 and r["rms"] < 2.0
    anchor = r["active"] and abs(r["shift"]) < 2.0 * 7.9883
    spatial = r["overlap"] < 0.5 and r["fraction"] < 0.5 and r["pitch"] >= 1.0 and r["kept"] > 0.5
    common = area and spatial and near and r["groups"] in (1, 2)
    fixed = common and anchor
    off = common and r["with_vertex"]

    def wins(name, level, pe=False):
        k = ("pe_" if pe else "") + name
        return r[k] > level and r[k + "_held"] > 0.0

    tests = ["gamma", "straight", "cloud", "tail"]
    complete = all(wins(p, 0.0) for p in tests)
    strict = all(wins(p, t) for p in tests)
    intensity = all(wins(p, t, True) for p in tests)
    other = r["pe_gain"] > 2.0 * np.log(max(2.0, r["pe_observed"])) + t and r["pe_gain_held"] > t
    given = other and intensity
    core = r["core"] > 0.0 and r["pe_core"] > 0.0
    both = signal and complete and given
    light = abs(r["pull_pe"]) <= 2.0
    lepton = wins("gamma", t) and wins("gamma", t, True)
    rim = wins("cloud", t) and wins("cloud", t, True)
    strong = fixed and both
    bkg = r["runner"]
    table = dict(
        raw=fixed and signal,
        area=fixed and signal and strict,
        shape=fixed and signal and complete,
        direct=fixed and given,
        signal=strong,
        firm=strong and strict,
        core=strong and core,
        light=strong and light,
        sharp=strong and rim,
        em=strong and lepton,
        dual=fixed and complete and given,
        secondary=strong and bkg,
        first=strong and not bkg,
        single=strong and r["groups"] == 1,
        clear=fixed and signal and complete and light and other,
        absolute=strong and r["pe_assigned"] >= 60.0,
        runner=fixed and bkg and given,
        independent=common and both,
        offset=off and both,
        stable=fixed and area and strict and other,
        high=strong and strict and core,
    )
    out = {}
    for name, ok in table.items():
        if not ok:
            continue
        for suffix, j in (
            [("", 2), ("_area", 1), ("_initial", 0)] if name in ("signal", "firm") else [("", 2)]
        ):
            z = attach(F, b, Y[:, j], ids)
            if z:
                out["tube_" + name + suffix] = z
    return out
