"""A two-body alternative to interpreting a resolvable turn as angular diffusion.
Masses in MeV. No particle-history input. See the PDG kinematics review, section 49.4.2.
"""

import numpy as np
from ..tracks.turn_precision import evaluate


def decay(test, beam):
    if beam != "pion":
        return None
    mpi, mu = 139.57039, 105.6583755
    theta = np.array([test["theta_in"], test["theta_out"]])
    b = 1.0 / (1.344 * np.cos(theta))
    if max(b) >= 1.0 or min(b) <= 0.0:
        return None
    g = 1.0 / np.sqrt(1.0 - b * b)
    scale = (mpi * mpi - mu * mu) / (2.0 * mpi)
    # The relative Lorentz factor is the scalar product of the four-velocities.
    # With continuous motion p* vanishes. A decay to a muon and a massless
    # neutral gives a sphere of radius (mpi^2-mu^2)/(2 mpi) in the pion frame.
    angle = test["turn"]
    gamma = float(g[0] * g[1] * (1.0 - b[0] * b[1] * np.cos(angle)))
    p = mu * np.sqrt(max(0.0, gamma**2 - 1.0))
    possible = bool(g[0] * mpi > g[1] * mu)
    return dict(
        pstar=float(p),
        expected=float(scale),
        positive_energy=possible,
        near=bool(possible and abs(p - scale) < p),
        above_half=bool(possible and 0.5 * scale < p < 1.5 * scale),
    )


def guards(tests, beam, method):
    out = []
    info = []
    for row in tests:
        z = decay(row, beam)
        keep = bool(z and z["near"])
        if method == "window":
            keep = bool(z and z["above_half"])
        if method == "zero":
            keep = False
        info.append(z)
        out.append(dict(row, continuous=bool(row["continuous"] and not keep)))
    return out, info


def rule_name(rule):
    return {
        "conservative": "both",
        "width": "joint",
        "selection": "bic",
        "narrow": "lower",
        "window": "both",
        "zero": "both",
    }[rule]


def evaluate_rule(A, beam, rule="conservative"):
    from ..tracks.turn_precision import regroup
    from .incident_view import estimate_column

    f = A["groups"]
    F = f["fractions"]
    b = A["beam_column"]
    tests = evaluate(A, beam)
    filtered, flags = guards(tests, beam, rule)
    G, j, drop = regroup(F, b, filtered, rule_name(rule))
    live = [i for i in range(F.shape[1]) if i not in drop]
    turns = [
        dict(t, left=j, right=live.index(t["right"])) for t in A["turns"] if t["right"] in live
    ]
    groups = (
        dict(f, fractions=G, hard_labels=G.argmax(1), shared_charge_pe=f["charges"][:, None] * G)
        if drop
        else f
    )
    return dict(
        count=G.shape[1] - 1,
        groups=groups,
        beam_column=j,
        incident=estimate_column(groups, j),
        turns=turns,
        first_turn_retained=bool(A["turns"] and A["turns"][0]["right"] not in drop),
        tests=tests,
        decay_tests=flags,
        pooled=drop,
        optical_labels=[A["optical_labels"][i - 1] for i in live[1:]] if beam != "muon" else [],
        mixed=A,
        hadronic=A["hadronic"],
        original_record=A.get("original_record"),
        endpoint_estimates=A.get("endpoint_estimates"),
    )
