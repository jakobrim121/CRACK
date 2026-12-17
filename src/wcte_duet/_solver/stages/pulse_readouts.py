"""Add independently supported forward-proton splits. Preserve earlier estimates."""

import numpy as np
from ..selection.pulse_rules import choose
from ..tracks.ordered_choice import apply
from ..tracks.gap_search import measure
from ..views.incident_view import estimate_column


def revise(F, b, orig, ids, gap, ordered):
    v, Y = gap or ({}, None)
    r, Q = ordered or (None, None)
    plan = choose(v, r)
    if "narrow" not in plan:
        return F, None
    c = plan["narrow"]
    if c == "gap":
        z = dict(start=0, order=1)
        a = v["candidate"]
        data = Y
        note = dict(
            source="gap",
            depth_cm=float(a["depth"]),
            angle_deg=float(a["turn"]),
            vertex_cm=a["vertex"],
            pitch=float(a["pitch"]),
            to_wall_cm=float(a["wall"]),
        )
    else:
        z = next(h for h in r["fits"] if h["start"] == c)
        a = z["jumps"][0]
        data = Q
        note = dict(
            source="ordered",
            depth_cm=float(a["depth"]),
            angle_deg=float(a["turn"]),
            vertex_cm=a["xyz"],
            pitch=float(a["pitch"]),
            to_wall_cm=float(a["wall"]),
        )
    G = apply(F, b, data, orig, z, ids)
    if G.shape == F.shape:
        return F, None
    assert np.allclose(G.sum(1), 1.0, atol=1.0e-9, rtol=0.0) and G.min(initial=0.0) >= -1.0e-9
    note["added"] = int(G.shape[1] - F.shape[1])
    note["first_outgoing_column"] = int(F.shape[1])
    return G, note


def interpret(out, beam, times):
    base = out["coherent"]["continuous"]
    b = base["beam_column"]
    if beam != "proton" or not b or out["velocity_split"] or out["continuity_info"].get("added"):
        return base.copy(), None
    Z = out["diagnostics"]["base"]
    h = out["diagnostics"]["ordered_beam"]
    v = measure(Z, beam, times)
    g = base["groups"]
    F = g["fractions"]
    raw = Z["groups"]["fractions"][:, Z["beam_column"]]
    G, info = revise(F, b, raw, g["pmt_ids"], v, h)
    if info is None:
        return base.copy(), None
    y = dict(g, fractions=G, shared_charge_pe=G * g["charges"][:, None], hard_labels=G.argmax(1))
    return dict(groups=y, beam_column=b, count=G.shape[1] - 1, incident=estimate_column(y, b)), info
