"""Compare merged light with two successive tracks, then check residual cones."""

from .entrance_readouts import view
from ..selection import coincident_rules
from ..selection import radial_rules
from ..tracks import coincident_track
from ..light import radial_atlas


def select(F, b, ids, depth, extra, active):
    if depth:
        j = coincident_rules.choose(depth[0]["rows"]).get("coincide_spatial")
        if j:
            return "merge", coincident_rules.remove(F, b, j)
    if active and extra and F.shape[1] <= 3:
        selected = radial_rules.options(extra[0], F, b, extra[1], ids, True).get("radial_confident")
        if selected is not None:
            return "track", selected
    return None, None


def apply(out, sp, times):
    prior = out["incidence"]
    if sp == "muon" or out["time_choice"]["changed"] or out["incidence_change"]:
        return prior, None, {}
    g = prior["groups"]
    b = prior["beam_column"]
    Z = out["diagnostics"]["base"]
    F = g["fractions"]
    ids = g["pmt_ids"]
    n = prior["count"]
    if n > 4 or not b:
        return prior, None, {}
    active = out["flux_tag"]["supported"]
    depth = coincident_track.measure(Z, sp, times, F, b)
    k, change = select(F, b, ids, depth, None, active)
    if not k and active and n in (1, 2):
        extra = radial_atlas.measure(Z, sp, times, F, b)
        k, change = select(F, b, ids, None, extra, active)
    else:
        extra = None
    info = dict(depth=depth and depth[0], cone=extra and extra[0])
    if not k:
        return prior, None, info
    return view(g, *change), k, info


def apply_stage(out, sp, times_ns, automatic) -> None:
    A, k, info = apply(out, sp, times_ns) if automatic else (out["incidence"], None, {})
    out.update(interleave=A, interleave_change=k)
    out["diagnostics"]["interleave"] = info
