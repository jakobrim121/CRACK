"""Test conditional updates from the simultaneous fit within the
preselected entrance population. The existing assignment is the reference.
"""

from wcte_duet.settings import minimum_pmts
from ..light.exchange_light import apply
import numpy as np


def options(F, b, current, z, Y, ids, q):
    before = current.shape[1] > F.shape[1]
    changed = not np.array_equal(current, F)
    x, h, u, v, s = Y.T
    assert not changed or np.array_equal(s, current[:, b])
    B = F[:, b]
    avail = B + F[:, 0]
    cut = np.log(19.0)
    needed = z["delta"] > cut and z["held"] > 0.0
    definite = z["hits"] - 1.645 * z["sigma"] >= minimum_pmts() and z["eligible"] > 0.84
    visible = z["hits"] >= minimum_pmts() and z["eligible"] > 0.5
    other = z["other"] - 1.645 * z["error"] >= minimum_pmts()
    lose = not visible or z["delta"] < 0.0
    veto = z.get("charged", 0.0) < -cut
    charged = z.get("charged", 0.0) > cut
    good = z["overlap"] > 0.5 and other
    strong = needed and definite
    support = strong and good and charged
    promote = not changed and support and z["prior"] < 0.5 and z["available"] > 0.75
    lead = z["sp"] != "electron" and z["other"] >= minimum_pmts()

    result = {}

    def valid(t):
        return len(np.unique(ids[t > 1.0e-10])) >= minimum_pmts()

    def put(name, first, add, method=None):
        if not valid(first):
            return
        G, _ = apply(F, b, first)
        if add:
            residue = np.maximum(0.0, B - first)
            if method == "optical":
                residue = np.minimum(avail - first, h)
            if not valid(residue):
                return
            G = np.column_stack([G, residue])
            G[:, 0] -= residue
        if np.array_equal(G, current):
            return
        assert G.min() > -1.0e-8 and np.allclose(G.sum(1), 1.0, atol=1.0e-8, rtol=0.0)
        result["aperture_" + name] = (G, b, "split" if add else "retain")

    if not changed:
        if promote:
            for name in ["combine", "new", "select", "enforce", "prefer", "average", "both"]:
                put(name, x, True)
        return result

    def undo(name):
        result["aperture_" + name] = (F, b, "undo")

    # An upper or lower optical envelope preserves any original ownership
    # within the credible region and only challenges incompatible tails.
    mean = 0.5 * (s + x)
    conservative = np.maximum(x, np.minimum(s, B))
    if lose:
        undo("invisible")
    if not strong:
        undo("require")
    if before and not definite:
        undo("threshold")
    if before and not visible:
        undo("prior")
    if not needed:
        undo("sufficient")
    if needed:
        put("joint", x, before)
        put("mid", mean, before)
        put("conservative", conservative, before)
        if strong:
            put("both", x, before)
        if z["length"] + 7.9883 < z["start"]:
            put("short", x, before)
        if z["start"] + 7.9883 < z["length"]:
            put("extend", x, before)
    flags = dict(
        confirmed=before and not veto,
        signal=before and charged,
        clear=before and (not veto or not good),
        adequate=before and lead,
        add=before or support,
        new=before or support,
        selected=lead and good,
        combined=(before and not veto) or support,
        classified=(before and (lead or not good)) or support,
        guarded=(before and not (veto and needed)) or support,
        thresholded=before and definite,
        kinematic=(before and not veto) or (support and visible),
    )
    for name, take in flags.items():
        if name == "thresholded" and not take and before:
            undo(name)
        elif before == take:
            continue
        else:
            put(name, s, take)
    # Compare the count and charge decisions independently.
    main = (before and not veto) or support
    for name, take, source in [
        ("combine", main, x),
        ("select", lead and good, x),
        ("average", main, mean),
        ("prefer", main, s),
        ("enforce", main, x),
        ("bright", charged and good, s),
        ("direct", lead, x),
        ("mixture", lead, mean),
    ]:
        if not strong:
            if lose or name == "enforce":
                undo(name)
            continue
        put(name, source, take)
    return result
