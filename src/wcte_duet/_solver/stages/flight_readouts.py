"""Add experimental in-flight decisions to the first-scatter readout.
Keep charge, ring count, candidate location and outgoing angles unchanged.
"""

from ..selection.flight_rule import from_fit
from ..decay.two_body_flight import profile


def decay_checks(out, beam):
    e = out["extended_vertex"]
    if beam != "pion" or not e:
        return None
    if e["source"] == "geometry":
        L = e["port_cm"]
        wall = e["L_in_cm"]
    elif e["source"] == "loss":
        L = e["vertex_cm"][2] + 134.8763
        wall = e["to_wall_in_cm"]
    elif e["source"] == "secondary":
        L = e["port_distance_cm"]
        wall = e["to_wall_in_cm"]
    else:
        raise ValueError(e["source"])
    return profile(e["theta_in_deg"], e["theta_out_deg"], e["angle_deg"], L, wall)


def score(out, beam):
    if beam == "muon":
        return None
    rules = from_fit(out, beam)
    decay = decay_checks(out, beam)
    simple = out["views"]["inclusive"]["count"] <= 2
    compatible = bool(decay and decay["distance"] <= 1.645 and simple)
    return dict(
        existing=bool(out["candidate"] is not None),
        proton=rules["proton"],
        extra=rules["upper"],
        two_body=bool(rules["upper"] and not compatible),
        angular_check=decay,
        decay_compatible=compatible,
    )


def apply_stage(out, sp, times_ns) -> None:

    out["flight"] = paths(out, sp, times_ns)


import numpy as np


def decisions(prev, compatible, delta, full, cut, ambient, gap, majority, same):
    odds = np.log(19.0)
    # Both full and truncated models constrain the calibration. Prefer the
    # ambient field if a luminous unbroken beam is inconsistent with all hits.
    absent = full < ambient - odds
    missing = delta > odds and cut > ambient + odds and gap > 2.0
    added = bool(prev or absent or missing)
    # A turn consistent with decay is still evidence of a departure from the
    # natural beam if the smooth path cannot describe most of the prompt PE.
    unbroken = bool(full > ambient + odds and delta < -odds and majority)
    decay = bool(compatible and unbroken)
    return dict(
        charge_path=added,
        supported=bool(added and not decay),
        strict=bool(added and not (compatible or (unbroken and same > 0.80))),
        absent=bool(absent),
        missing=bool(missing),
        natural=unbroken,
        decay=decay,
    )


def paths(out, beam, times_ns):
    if beam == "muon":
        return None
    from ..beam.unbroken import measure

    old = score(out, beam)
    a = out["views"]["inclusive"]
    g = a["groups"]
    b = a["beam_column"]
    value = measure(a, beam, times_ns)
    if value is None:
        return dict(
            old,
            **decisions(old["extra"], False, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.0),
            measurable=False,
        )
    note, cols = value
    if beam == "proton":
        # The tag may survive even if no turn passes the geometric cuts.
        # Keep the two fitted paths so their endpoints are still accessible.
        out["proton_path"] = note
    S, A = cols[:, :2].T
    z = S / A
    B = g["fractions"][:, b] if b else np.zeros_like(S)
    w = np.minimum(2.0, g["charges"])
    same = 2.0 * w @ np.minimum(z, B) / max(1.0e-8, w @ (z + B))
    result = decisions(
        old["extra"],
        old["decay_compatible"],
        note["delta"],
        note["full"]["score"],
        note["cut"]["score"],
        note["ambient"]["score"],
        note["deficit"],
        note["full"]["equiv"] > 0.5 * note["observed"],
        same,
    )
    return dict(old, **result, measurable=True, delta=note["delta"], agreement=float(same))
