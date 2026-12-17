"""Allow the four-way trajectory comparison above the decay envelope.
Use the same raw amplitudes and corner when a proposed deflection is still
consistent with an ordinary trajectory after scattering in water.
"""

import numpy as np
from ..tracks.path_duel import GAIN, basis, coarse, first_candidate, fit, seeds, water
from ..decay.two_body_flight import profile


def measure(Z, beam, times_ns):
    if beam != "pion":
        return
    W = Z["baseline"]
    q = W["geometry_q"]
    flags = first_candidate(q, beam)
    if not flags or W.get("merged"):
        return
    t = q["tests"][0]
    e = q["turns"][0]
    if not flags["above_limit"]:
        return
    kin = {}
    if beam == "pion":
        kin = profile(
            e["theta_in_deg"], e["theta_out_deg"], e["angle_deg"], t["length"], e["L_in_cm"]
        )
        if flags["above_limit"] and (not kin or kin["distance"] > 3.0) and t["radius2"] > 36.0:
            return
    if min(t["out_cm"], t["length"]) < 1.0:
        return
    from .unbroken import measure as initial

    baseline = initial(Z, beam, times_ns)
    if not baseline:
        return
    base, _ = baseline
    pos, norm, rev, *_ = water(beam)
    g = Z["groups"]
    ix = rev[g["pmt_ids"]]
    Y = np.bincount(ix, weights=g["charges"] / GAIN, minlength=len(pos))
    X = basis(beam, Y)
    B = 0.05 * X[:, 0] + 0.25 * X[:, 1]
    notes = {}
    columns = []
    modes = []
    for kind in (
        ["smooth", "decay", "elastic", "loss"] if beam == "pion" else ["smooth", "elastic", "loss"]
    ):
        a = list(seeds(beam, e, t, base, kind))
        if not a:
            continue
        scores = [coarse(beam, v, pos, norm, Y, B) for v in a]
        order = np.argsort(scores)[::-1]
        indices = [order[0]]
        # Always include the best natural trajectory if the best fit ends early.
        alt = next((j for j in order[1:] if a[j]["complete"] != a[order[0]]["complete"]), None)
        if alt is not None:
            indices.append(alt)
        for j in order[1:]:
            if len(indices) >= 3:
                break
            if all(
                max(abs(a[j][k] - a[m][k]) for k in ("rem", "L", "s", "daughter")) > 3.0
                for m in indices
            ):
                indices.append(j)
        trials = [fit(beam, a[i], pos, norm, Y, X) for i in indices]
        note, S, D, A = max(trials, key=lambda z: z[0]["score"])
        note.update(
            trials=len(a),
            best_complete=max((z[0]["score"] for z in trials if z[0]["complete"]), default=None),
        )
        notes[kind] = note
        modes.append(kind)
        columns.extend([S[ix] / A[ix], D[ix] / A[ix]])
    if not notes:
        return
    record = dict(
        models=notes,
        modes=modes,
        turn=t["turn"],
        radius=t["radius2"],
        opening_in=t["theta_in"],
        opening_out=t["theta_out"],
        distance=t["length"],
        out_cm=t["out_cm"],
        right=int(e["right"]),
        turns=len(q["turns"]),
        base=base["full"]["score"],
        cut=base["cut"]["score"],
        ambient=base["ambient"]["score"],
        sum_pe=float(Y.sum()),
        n_eff=t["n_eff"],
    )
    record.update(
        earlier=not flags["above_limit"],
        decay=kin or None,
        raw_vertex=bool(Z["first_vertex"]),
        candidate=bool(Z["candidate"]),
    )
    return record, np.column_stack(columns)
