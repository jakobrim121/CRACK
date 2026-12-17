"""A mixed depth distribution must be distinguishable from a boundary
between successive emissions. Use the module results as a robustness check.
"""

import numpy as np
from .depth_rules import decisions as basis, remove as remove


def decisions(r):
    a = basis(r)
    if not a:
        return {}
    t = np.log(19.0)

    def test(prefix):
        g = lambda k: r[prefix + k]
        info = g("information") > t
        held = g("evidence") > t and g("held") > 0.0
        strong = g("held") > t and g("pull") > 1.645
        return info and held, info and strong

    f, s = test("digit_")
    b, u = test("digit_back_")
    v, q = test("cell_")
    w, p = test("cell_back_")
    same = r["fine"] > 0.75
    measured = r["fine"] > r["digit_smear"]
    robust = measured and r["fine"] > r["digit_back_smear"]
    precise = "depth_precise" in a
    valid = "depth_valid" in a
    adequate = "depth_shape" in a
    visible = precise and f and b and robust
    long = r["length"] >= 4.0 * 7.9883
    balanced = abs(r["order"] - 0.5) < 0.25
    # Predeclared coarse length and reversed-order comparisons explicitly
    # follow the short-segment diagnostic. Use as development results only.
    tests = dict(
        base=precise,
        length=precise and long,
        reverse=precise and r["earlier"] > 0.5,
        direction=precise and (long or r["earlier"] > 0.5),
        spatial=precise and f and measured,
        information=visible,
        finer=precise and same and robust,
        strict=visible and s and u and same,
        pulse=visible and v and w,
        front=precise and f and v,
        coarse=precise and f and b and v and w and measured,
        modules=visible and min(r["cell_held"], r["cell_back_held"]) > 0.0,
        depth=valid and f and b and robust and same,
        stable=valid and s and u and robust and balanced,
        covered=adequate and f and b and robust and same and balanced,
        profile=adequate and s and u and robust and balanced,
        projected=adequate and s and u and q and p and balanced,
        cell=adequate and v and w and f and b and robust,
        evidence=precise and f and b,
        gate=precise and same and robust and (s or u),
    )
    return {
        "coincide_" + k: r["common"] * min(r["first"], r["next"]) for k, y in tests.items() if y
    }


def choose(rows):
    groups = {}
    for r in rows:
        for k, v in decisions(r).items():
            groups[k] = max(groups.get(k, (-np.inf, 0)), (v, r["j"]))
    return {k: j for k, (value, j) in groups.items()}
