"""Use the measured start of an incoming flight to recover its short cone.
An independent extra-track check compares hit patterns within mPMTs.
Use one process for each simultaneous fit.
"""

import numpy as np
from .entrance_readouts import view
from ..beam import entry_weight
from ..selection import weight_rules
from ..light import ripple_cone
from ..selection import ripple_rules


def primary_choice(r):
    credible = (
        r["weights"]
        and r["robust"] > np.log(19.0)
        and r["entry"] > 0.0
        and r["longer"] > 0.0
        and r["angle"] < 6.0
        and r["pull"] < 2.0
        and r["timing"] < 4.0
        and r["near"] > 0.5
    )
    return "weight_near" if credible else "weight_union"


def select(F, b, ids, primary, extra, active):
    if primary and primary[0]["added"]:
        rec, Y = primary
        modes = weight_rules.options(rec, F, b, Y, ids)
        k = primary_choice(rec)
        if k in modes:
            return k, modes[k]
        if "weight_union" in modes:
            return "weight_union", modes["weight_union"]
    if active and extra:
        rec, Y = extra
        selected = ripple_rules.options(rec, F, b, Y, ids, True).get("ripple_verified")
        if selected is not None:
            return "cone", selected
    return None, None


def apply(out, sp, times):
    prior = out["spectrum"]
    if sp == "muon" or out["time_choice"]["changed"]:
        return prior, None, {}
    g = prior["groups"]
    b = prior["beam_column"]
    Z = out["diagnostics"]["base"]
    F = g["fractions"]
    ids = g["pmt_ids"]
    n = prior["count"]
    if n > 3:
        return prior, None, {}
    active = out["flux_tag"]["supported"]
    primary = entry_weight.measure(Z, sp, times, F, b)
    extra = None
    if active and n in (1, 2) and not (primary and primary[0]["added"]):
        extra = ripple_cone.measure(Z, sp, times, F, b)
    k, change = select(F, b, ids, primary, extra, active)
    info = dict(entrance=primary and primary[0], cone=extra and extra[0])
    if not k:
        return prior, None, info
    return view(g, *change), k, info


def apply_stage(out, sp, times_ns, automatic) -> None:
    A, k, info = apply(out, sp, times_ns) if automatic else (out["spectrum"], None, {})
    out.update(incidence=A, incidence_change=k)
    out["diagnostics"]["incidence"] = info
