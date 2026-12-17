"""Conditional interactions in previously fitted outgoing paths.
Decisions consume only measured arrays and computed optical diagnostics.
An alternative split preserves each original column sum, a cone can use
only unclaimed pulse membership. A possible conversion/duplicate blocks
further splitting. Keep the incoming group and flight tag unchanged.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from . import crossarm_rules
from . import relay_rules
from . import ripple_rules
from . import radial_rules
from . import tworays_rules


def evidence(z, F, b, Y, ids, sp):
    if not z or sp != "proton":
        return {}
    assert b == z["tag"]
    take = {}
    for i, r in enumerate(z["rows"]):
        j = r["j"]
        margin = r["optical_margin"]
        if r["sp"] != sp or not (r["prob"] >= 0.95 and r["delay"] <= 1.0 and r["rms"] <= 2.0):
            continue
        if (
            min(len(np.unique(ids[x > 1.0e-10])) for x in (Y[:, i], F[:, j] - Y[:, i]))
            < minimum_pmts()
        ):
            continue
        if min(r["consistency"], r["whole"], r["alt"]) <= 0.0:
            continue
        hold = r["held"] > 0.0
        well = r["min_pull"] >= -3.0 and r["max_pull"] <= 3.0
        narrow = r["min_pull"] >= -2.0 and r["max_pull"] <= 2.0
        t = np.log(19.0)
        high = r["alt"] > t
        angular = r["pitch"] >= 1.0
        multi = F.shape[1] > 3
        variations = dict(
            nominal=high and well,
            bright=high and r["max_pull"] <= 3.0,
            strict=high and narrow,
            angular=high and angular and well,
            reinforced=well and hold and (high or (angular and margin >= 1.0)),
            held=well and (high or (hold and margin >= 1.0 and r["average"] > 0.0)),
            sampled=high and margin >= 1.0 and well,
            protect=high and (well if multi else narrow),
            profile=well and (high or (hold and r["average"] > 0.0 and multi)),
            odds=well and (high or (hold and multi)),
            direct=(high or (hold and multi)) and r["max_pull"] <= 3.0,
            continuous=well,
            broad=high and r["min_pull"] >= -3.0,
        )
        for key, good in variations.items():
            if good:
                take.setdefault(key, []).append((j, i))
    out = {}
    for key, items in take.items():
        G = F.copy()
        added = []
        for j, i in items:
            assert j != b
            G[:, j] = Y[:, i]
            added.append(F[:, j] - Y[:, i])
        out[key] = np.column_stack([G, *added]), b
    return out


def collect(F, b, ids, sp, active, data):
    m = F.shape[1] - 1
    if not b or sp == "muon" or m < 2:
        return {}
    P = {}
    for name, fn in [
        ("crossarm", crossarm_rules.options),
        ("relay", relay_rules.options),
        ("ripple", ripple_rules.options),
        ("radial", radial_rules.options),
    ]:
        if name in data:
            z, Y = data[name]
            P.update(fn(z, F, b, Y, ids, active))
    for name in ("sphere", "common"):
        if name not in data:
            continue
        for mode, j in tworays_rules.choose(data[name][0]["rows"]).items():
            if mode in (
                "tworays_area",
                "tworays_local",
                "tworays_shape",
                "tworays_pair",
                "tworays_core",
            ):
                P[mode.replace("tworays", name)] = tworays_rules.remove(F, b, j)
    if active and "recross" in data:
        z, Y = data["recross"]
        P.update(evidence(z, F, b, Y, ids, sp))
    return P
