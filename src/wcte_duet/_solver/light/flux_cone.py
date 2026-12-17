"""Check distinct PMT support and reuse of previously assigned light."""

from .margin_circle import (
    measure as circle,
    module,
    water,
    rays,
    edge,
    GAIN,
    PORT,
    neighbors,
    contrast,
    DSP,
)
from ..selection.circle_rules import tests
from ..sharing.secondary_budget import occupancy

import numpy as np


def measure(Z, beam, times, F, b):
    trial = circle(Z, beam, times, F, b)
    if not trial:
        return
    a, Y = trial
    keep = tests(a)
    if not (
        keep["shape"] and a["active"] and abs(a["shift"]) < 2.0 * 7.9883 and a["complete"] < 0.55
    ):
        return
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    grey = F[:, 0]
    w = np.minimum(q, 2.0)
    x = np.array(a["vertex"]) - PORT
    p, n, rev, *_ = water(beam)
    i = rev[ids]
    mod = module(beam)
    R = rays(p, n, x)
    K = neighbors(beam)

    def add(s):
        return np.bincount(i, weights=s, minlength=len(p))

    y = add(q * grey / GAIN)
    known = add(q * (1.0 - grey) / GAIN)
    B = 0.5 * (K @ (K @ y)) + 0.045 * (K @ known) + (0.12 * y.sum() + 1.0) / len(y)
    u = np.array(a["axis"])
    L = a["length"]
    op = np.radians(a["op"])
    S = a["amp"] * edge(R, u, op, L, a["sp"])[0][0]
    claim = S / (S + B)
    assert np.max(abs(Y[:, 1] - grey * claim[i])) < 1.0e-7
    vis = Y[:, 0] * w
    mass = add(vis)
    mass /= max(1.0e-10, mass.sum())
    # Estimate whether other groups already explain this light. Compare
    # direct support in each fitted footprint and their module-level overlap.
    overlap = []
    same = []
    cross = []
    for j in range(1, F.shape[1]):
        h = add(w * F[:, j])
        h /= max(1.0e-10, h.sum())
        both = np.bincount(mod, weights=mass)
        z = np.bincount(mod, weights=h)
        if j == b:
            a["incident_overlap"] = np.minimum(both, z).sum()
            continue
        overlap.append(np.minimum(both, z).sum())
        same.append(claim @ h)
        cross.append(np.sqrt(mass * h).sum())
    a.update(overlap=max([0.0] + overlap), fraction=max([0.0] + same), cross=max([0.0] + cross))
    if a["overlap"] >= 0.5 or a["fraction"] >= 0.5:
        return
    return update(grey, ids, q, beam, a, Y)


def update(grey, ids, q, sp, r, Y):
    u = np.asarray(r["axis"])
    x = np.array(r["vertex"]) - PORT
    p, n, rev, *_ = water(sp)
    i = rev[ids]
    R = rays(p, n, x)
    K = neighbors(sp)
    mod = module(sp)

    def field(L):
        return r["amp"] * edge(R, u, np.radians(r["op"]), L, r["sp"])[0][0]

    total = field(r["length"])
    arm = np.minimum(total, field(r["visible"]))

    def pool(a):
        return np.bincount(i, weights=a, minlength=len(p))

    y = pool(q * grey / GAIN)
    other = pool(q * (1.0 - grey) / GAIN)

    def diffuse(Z):
        return 0.5 * (K @ (K @ Z)) + (0.12 * Z.sum() + 1.0) / len(y)

    known = 0.045 * (K @ other)
    B = diffuse(y) + known
    assert np.max(abs(Y[:, 1] - grey * (total / (B + total))[i])) < 1.0e-7
    original = B.copy()
    for _ in range(12):
        rest = y * B / (B + total)
        B = known + diffuse(rest)
    base = grey * (arm / (total + B))[i]
    # Counterfactual with the original unassigned charge density in the
    # null comparison. This conditional profile is not a second observation.
    P = total + B
    value = (y * np.log(P / original) + original - P) / DSP
    gain, held, pull = contrast(value, y, mod)
    occ, sig, prob = occupancy(i, q, base)
    charge = q @ base / GAIN
    note = dict(
        clean_gain=gain,
        clean_held=held,
        clean_pull=pull,
        clean_light=charge,
        clean_sites=occ,
        clean_sigma=sig,
        clean_pass=prob,
        clean_ratio=charge / max(0.01, arm.sum()),
        clean_pull_pe=(charge - arm.sum()) / np.sqrt(1.0 + DSP * arm.sum()),
        diffuse=B.sum(),
        update=np.max(abs(B - known - diffuse(y * B / (B + total)))),
    )
    assert np.max(base - grey) < 1.0e-8 and base.min() >= -1.0e-8
    return dict(r, **note), base


def accept(r):
    return (
        r["clean_pass"] > 0.95
        and r["clean_held"] > 0.0
        and r["clean_gain"] > 2.0 * np.log(max(2.0, r["observed"])) + np.log(19.0)
        and abs(r["time"]) < 1.0
        and r["rms"] < 2.0
        and r["modules"] >= 4
        and r["sectors"] >= 4
        and r["held_sites"] >= 8.0
    )
