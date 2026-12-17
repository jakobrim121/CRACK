"""Test depth overlap and light predicted on omitted modules.
One source can be joined to the assigned incoming column.
"""

import numpy as np
from .continuous_rules import merge as remove  # noqa: F401 (re-export)


def decisions(r):
    t = np.log(19.0)
    pitch = 7.9883

    def favor(name, cut=t):
        return r[name] > cut and r[name + "_held"] > 0.0

    supported = favor("predict") and favor("pulse") and favor("area", 0.0)
    edge = favor("sharp") and favor("edges", 0.0)
    # Large separation along the beam, different group times, or a
    # positive likelihood for extra light each argue against a merge.
    near = abs(r["delay"]) <= 1.0 and max(r["time0"], r["time1"]) < 2.0
    omit = r["additional"] < 0.0 and r["extra_raw"] < 0.0
    weak = r["additional"] < t and r["extra_raw"] < t
    alike = 0.25 < r["earlier"] < 0.75 and r["common"] > 0.5 and r["ks"] < 0.5
    stable = r["spread"] <= 2.0 * pitch and r["rangewidth"] <= 4.0 * pitch
    shape = r["modules"] > 0.75 and min(r["first"], r["next"]) > 0.75
    pooled = r["visible"] > 0.8 * (r["left"] + r["right"])
    beam = min(r["onfirst"], r["onnext"]) > 0.5
    consistent = abs(r["bias"]) < pitch and r["drift"] < 2.0 * pitch
    precise = r["common"] > 0.75 and r["ks"] < 0.25
    shallow = r["maxturn"] < 7.0
    basic = supported and alike and near
    compatible = basic and shape and weak
    full = compatible and omit and stable and edge
    robust = full and precise and consistent and beam
    policies = dict(
        direct=basic,
        light=basic and omit,
        depth=basic and consistent and weak,
        shape=compatible,
        valid=full,
        stable=compatible and stable,
        edge=compatible and edge,
        close=compatible and consistent,
        precise=compatible and precise,
        clean=full and consistent and shallow,
        confirmed=robust,
        bright=full and pooled and beam,
        simple=compatible and beam,
        small=full and r["right"] <= r["left"] / 2.0,
        common=basic and pooled and stable and omit and edge,
        intense=full and r["modules"] > 0.9,
        complete=full and precise,
        one=full and r["groups"] == 2,
        several=full and r["groups"] > 2,
        predicted=basic and omit and beam and stable and pooled,
    )
    return {
        "depth_" + k: r["common"] * min(r["first"], r["next"]) for k, v in policies.items() if v
    }
