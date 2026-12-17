"""Require independent start support on the alternative incident column.
The thresholds compare likelihood or observed fractional charge, not truth.
"""

import numpy as np


def choose(note):
    b = note["tag"]
    rows = note["rows"]
    if not b or len(rows) < 2:
        return {}
    h = {z["j"]: z for z in rows}
    base = h[b]
    threshold = np.log(19.0 * (len(rows) - 1))
    out = {}
    votes = {}
    for name in ["score", "robust", "entry", "longer", "arc", "broad", "full", "covered"]:
        j = max(rows, key=lambda z: z[name])["j"]
        votes[name] = j
        if j != b and h[j][name] > max(0.0, base[name]) + threshold:
            out["id_" + name] = j
    for j, r in h.items():
        if j == b:
            continue

        def supports(*names):
            return all(votes[a] == j and r[a] > threshold + max(0.0, base[a]) for a in names)

        primary = supports("score", "robust")
        shared = supports("full", "covered")
        earlier = supports("entry", "longer")
        edge = supports("arc", "broad")
        reliable = min(r["earlyFrac"], r["lateFrac"]) > 0.5 and r["pull"] < 2.0 and r["pull2"] < 2.0
        shape = r["near"] > 0.75 and r["angle"] < 6.0 and r["offset"] < 6.0
        clean = r["timing"] < 4.0
        alternative = base["near"] < 0.5 or base["score"] < 0.0 or base["entry"] < 0.0
        anchored = primary and earlier and reliable
        edgecase = primary and (earlier or edge) and shared and shape
        test = dict(
            start=primary and earlier,
            brightness=primary and shared,
            defined=anchored,
            double=anchored and shared,
            optical=edgecase,
            clear=edgecase and alternative,
            light=primary and reliable and shape,
            all=anchored and edgecase and clean,
            port=earlier and edge and reliable,
            other=primary and alternative,
            edge=primary and edge,
            sure=primary and alternative and shape and clean and reliable,
            absolute=primary and earlier and r["earlyFrac"] > base["earlyFrac"],
            visible=earlier and primary and shared and clean,
            majority=shared and earlier and reliable,
        )
        for mode, flag in test.items():
            if flag:
                out["id_" + mode] = j
    return out
