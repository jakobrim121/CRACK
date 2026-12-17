"""Analytic incoming-trajectory comparison with separate hadronic and inclusive groups.
The same incoming fraction is used in both. Indexing is local to each set of groups.
"""

import numpy as np
from .bracket_view import tests, split
from .isolated_view import evidence as evidence, apply
from .incident_view import estimate_column


def matrices(W, b, rows, trial, rule):
    accepted = bool(trial and tests(trial[1])[rule])
    X, bx = apply(W, b, rows, "restoreC")
    uf = trial[0] if accepted else None
    G = split(W, b, uf) if accepted else W
    pure = split(X, bx, uf) if accepted else X
    if b:
        assert np.array_equal(G[:, b], pure[:, bx])
    return G, pure, bx, accepted


def assemble(W, rows, trial, rule="floorF"):
    if rule not in (
        "floorF",
        "resolvedF",
        "bracketF",
        "spacingF",
        "extentF",
        "centerF",
        "physicalF",
        "yieldF",
        "interiorF",
        "volumeF",
        "localF",
        "halfF",
    ):
        raise ValueError(rule)
    b = W["beam_column"]
    g = W["groups"]
    M, P, k, accepted = matrices(g["fractions"], b, rows, trial, rule)

    def view(F, j):
        h = dict(
            g, fractions=F, hard_labels=F.argmax(1), shared_charge_pe=g["charges"][:, None] * F
        )
        return dict(groups=h, beam_column=j, count=F.shape[1] - 1, incident=estimate_column(h, j))

    mixed = view(M, b)
    pure = view(P, k)
    turn = None
    if accepted:
        z = trial[1]
        turn = dict(
            depth_cm=z["depth"],
            vertex_cm=z["vtx"],
            angle_deg=z["turn"],
            to_wall_in_cm=z["towall"],
            pitch_ratio=z["pitch"],
            meets_spacing=z["pitch"] >= 1.0,
            mixed_columns=(b, M.shape[1] - 1),
            hadron_columns=(k, P.shape[1] - 1),
        )
    return dict(
        **mixed,
        hadron=pure,
        additional_first_turn=turn,
        profile_tests=tests(trial[1]) if trial else {},
        transport=trial[1] if trial else None,
        secondary_evidence=rows,
        grouping_rule=rule,
        baseline=W,
    )
