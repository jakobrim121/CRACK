"""Combined analytic hadronic and inclusive readouts. No simulation-only inputs.
Keep a single optical search. No sharing of solver state across concurrent threads.
"""

import numpy as np
from ..sharing.secondary_yield import measure as absolute
from .surface_light import measure as surface
from .pedestal_light import projection as pedestal
from ..tracks.pair_projection import project
from .conversion_pair import proposal
from ..beam.loss_turn import search as loss_search, choices as loss_policies
from ..views.bracket_view import split
from ..views.incident_view import estimate_column
from ..vertices.first_junction import distance_cm


def measurements(Z, beam, times_ns, *, conversions=True, velocity=True):

    rows = Z["secondary_evidence"]
    checks = absolute(Z, beam, times_ns)
    local = surface(Z, beam)
    tests = proposal(Z, beam) if conversions else None
    move = loss_search(Z, beam) if velocity else None
    assert len(rows) == len(checks) == len(local)
    return dict(base=Z, tests=tests, local=local, checks=checks, move=move)


def interpret(data, *, mode="thinY", velocity="smoothV"):
    Z = data["base"]
    W = Z["baseline"]
    g = W["groups"]
    F = g["fractions"]
    t = W["beam_column"]
    rows = Z["secondary_evidence"]
    checks = data["checks"]
    local = data["local"]
    move = data["move"]
    first = Z["incident"]["fraction"] if Z["additional_first_turn"] else None
    if mode.endswith("P"):
        if not data["tests"]:
            raise ValueError("Photon tests not run")
        measurements, info = data["tests"]
        A, b = project(
            F, t, list(zip(rows, local, checks, strict=True)), first, measurements, info, mode
        )
    elif mode.endswith("Y"):
        A, b = pedestal(F, t, rows, checks, local, first, mode)
    elif mode.endswith("U"):
        from .surface_light import projection

        A, b = projection(F, t, rows, checks, local, first, mode)
    else:
        raise ValueError("Unknown secondary rule")
    M = Z["groups"]["fractions"]
    incident = Z["first_vertex"]
    position = Z.get("candidate") or incident
    changed = bool(move and velocity and loss_policies(move[0])[velocity])
    if changed:
        v, left = move
        assert first is None and t and b
        A = split(A, b, left)
        M = split(M, t, left)
        edge = dict(
            source="loss",
            vertex_cm=v["vertex"],
            port_distance_cm=distance_cm(v["vertex"]),
            incoming=v["incoming"],
            outgoing=v["outgoing"],
            angle_deg=v["turn"],
            to_wall_in_cm=v["towall"],
            pitch_ratio=v["pitch"],
            meets_spacing=v["pitch"] >= 1.0,
            theta_in_deg=v["opening"],
            theta_out_deg=v["exit"],
            hadron_columns=(b, A.shape[1] - 1),
            mixed_columns=(t, M.shape[1] - 1),
        )
        if not incident or edge["port_distance_cm"] < incident["port_distance_cm"]:
            incident = edge
            position = edge

    def group(G, j):
        h = dict(
            g, fractions=G, hard_labels=G.argmax(1), shared_charge_pe=G * g["charges"][:, None]
        )
        return dict(groups=h, count=G.shape[1] - 1, beam_column=j, incident=estimate_column(h, j))

    if t:
        assert np.array_equal(M[:, t], A[:, b])
    return dict(
        hadron=group(A, b),
        inclusive=group(M, t),
        first_vertex=incident,
        candidate=position,
        velocity_split=changed,
        rule=mode,
        velocity_rule=velocity,
    )
