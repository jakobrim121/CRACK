"""Interruptions of the primary and a competing conversion at the endpoint.
All decisions use measured inputs. The shared-vertex fit has precedence.
"""

from .entrance_readouts import view
from ..beam.unbroken import one_event
from ..light.clockside_field import measure as clock
from ..tracks.overlay_tag import update
from ..selection import continuous_rules
from ..selection import predict_rules
from ..selection import spill_rules
from ..beam.continuous_test import measure as joint
from ..beam.predict_beam import measure as turn
from ..tracks.prong_scatter import measure as arm
from ..light.spill_field import measure as cascade


def alternatives(Z, sp, times, base, locked):
    if sp == "muon" or not base["beam_column"] or locked:
        return {}, {}
    b = base["beam_column"]
    g = base["groups"]
    F = g["fractions"]
    q = g["charges"]
    ids = g["pmt_ids"]
    choices = {}
    notes = {}
    bundle = joint(Z, sp, times, F, b, None)
    if bundle:
        trials = continuous_rules.choose(bundle[0], sp)
        if "blend_simple" in trials:
            j = trials["blend_simple"]
            choices["smooth"] = view(g, *continuous_rules.merge(F, b, j))
            notes["join"] = j
            return choices, notes
    prong = arm(Z, sp, times)
    if prong:
        query = cascade(Z, sp, times, F, b, prong[0])
        if query:
            W = Z["baseline"]["groups"]["fractions"]
            candidates = spill_rules.propose(query[0], prong[0], F, b, W, sp)
            if "spill_dark" in candidates:
                row = candidates["spill_dark"]
                choices["arc"] = view(g, *spill_rules.apply(F, b, W, [row]))
                notes["arc"] = row[0]
                return choices, notes
    trial = turn(Z, sp, times, F, b, None)
    if trial and trial[0].get("fits"):
        detail, mapping = predict_rules.test(*trial, F, b, ids, q, sp)
        if "forecast_strict" in mapping:
            j, G, t = mapping["forecast_strict"]
            choices["turn"] = view(g, G, t)
            notes["turn"] = trial[0]["fits"][j]
    return choices, notes


def apply_stage(out, sp, times_ns) -> None:
    Z = out["diagnostics"]["base"]
    # The shared-vertex fit returns a fresh groups object when it takes priority.
    lock = out["aperture"]["groups"] is not out["entrance"]["groups"]
    with one_event():
        candidates, detail = alternatives(Z, sp, times_ns, out["aperture"], lock)
        pulse = clock(Z, sp, times_ns)
        out["overlay_tag"] = update(sp, out["entrance_tag"], pulse[0] if pulse else None)
    out["overlay_entry"] = candidates.get("smooth", candidates.get("arc", out["aperture"]))
    out["overlay"] = candidates.get("turn", out["overlay_entry"])
    out["overlay_change"] = detail
