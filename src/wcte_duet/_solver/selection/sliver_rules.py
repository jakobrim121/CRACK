"""Hypotheses for a new entrance column. Existing light is left in place.
The tested beam reassignment is separate from the total tag.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def tests(r, tagged):
    t = np.log(19.0)

    def good(name, c=t):
        return r[name] > c and r[name + "_held"] > 0.0

    cells = np.log(2.0 * np.pi / 0.020)
    measured = r["visible"] >= minimum_pmts() and r["sectors"] >= 4 and r["modules"] >= 4
    secure = r["visible"] - 1.645 * r["spread"] >= minimum_pmts()
    eligible = r["inside"] >= 0.0
    physical = abs(r["deviance"]) < 2.0 and r["lateral"] < 0.09 and r["available"] > 0.5
    valid = measured and eligible and physical
    positive = good("conditional") and r["delta"] > t
    base = valid and positive
    raw = good("smooth") and good("smooth_pe")
    component = good("smooth_area", 0.0) and good("smooth_mark", 0.0)
    local = good("smooth_local", 0.0)
    separate = r["overlap"] < 0.25 and r["coincidence"] < 0.5
    distinct = r["overlap"] < 0.5 and r["coincidence"] < 0.5
    sufficient = r["delta"] > t + cells and good("smooth", t + cells)
    verify = good("neighbor") and good("neighbor_pe")
    stable = r["smooth_pull"] > 1.645 and r["conditional_pull"] > 1.645
    poor = r["prior_score"] < 0.25 or r["old"] < minimum_pmts()
    distant = r["old_direct"] < 0.25
    strong = base and secure and raw and sufficient and distinct
    clean = strong and separate and component and stable and local
    conflict = r["prior_score"] < 0.5 and distant
    absent = r["tag"] == 0
    short = r["length"] <= 7.9883
    lead = base and separate and raw and secure
    spec = dict(
        signal=base,
        raw=base and raw,
        lead=lead,
        strict=strong,
        clean=clean,
        local=strong and local,
        shape=strong and component,
        stable=strong and stable,
        distinct=strong and separate,
        firm=strong and verify,
        bright=strong and good("bright") and good("dark", 0.0),
        clear=strong and conflict,
        short=lead and short,
        poor=lead and poor,
        new=lead and absent,
        port=lead and distant,
        early=lead and conflict and short,
        direct=clean and verify,
        alone=clean and conflict,
        consistent=clean and verify and conflict,
        sparse=valid and positive and raw and short and separate,
        off=strong and poor and distant,
        verified=strong and tagged and verify and conflict,
        optical=strong and verify and poor,
        quiet=lead and tagged and distant,
        supported=clean and tagged,
        active=strong and tagged,
        bare=measured and positive and distinct,
        wide=lead and tagged,
    )
    return [k for k, ok in spec.items() if ok]
