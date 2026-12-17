"""Consistency of a measured junction with the same particle diffusing in water.
The primary mass comes from the known incident species. All energies here are inferred.
"""

from functools import lru_cache
import numpy as np
from ..beam_material import stopping, scattering_power


@lru_cache(2)
def table(beam):
    m = {"pion": 139.57039, "proton": 938.27208816}[beam]
    n = 1.344
    lo = m * (1 / np.sqrt(1.0 - 1 / n**2) - 1.0) + 30.0
    u = np.geomspace(lo, 5000.0, 4097)
    mid = (u[:-1] + u[1:]) / 2
    cm = np.r_[0.0, np.cumsum(np.diff(u) / stopping(mid, m)) * 0.1]
    theta = np.arccos(1.0 / (n * np.sqrt(1.0 - (m / (m + u)) ** 2)))
    return theta, cm, u, 10.0 * scattering_power(u, m)


def evaluate(A, beam):
    if beam == "muon" or not A["turns"]:
        return []
    theta, cm, ke, power = table(beam)
    fit = A["groups"]
    q = fit["charges"]
    F = fit["fractions"]
    indices = fit["pmt_ids"]
    out = []
    x = (np.arange(32) + 0.5) / 32.0
    for edge in A["turns"]:
        a, b = edge["left"], edge["right"]
        if a != A["beam_column"]:
            continue
        ti, to = np.deg2rad([edge["theta_in_deg"], edge["theta_out_deg"]])
        angle = np.deg2rad(edge["angle_deg"])
        rd = float(np.interp(0.5 * (ti + to), theta, cm))
        # Under continuity, estimate the stopping distance from the joined opening.
        # Convert the outgoing charge to an equivalent path using both arms' light.
        lin = float(edge["port_cm"])
        mass = q @ F[:, [a, b]]
        w = np.minimum(q, 2.0) @ F[:, [a, b]]
        if min(lin, rd, *mass, *w) <= 0.0:
            continue
        s1 = np.mean(np.sin(np.interp(rd + lin * x, cm, theta)) ** 2)
        stop = min(float(edge["L_out_cm"]), rd)
        lout = stop
        for _ in range(3):
            s2 = np.mean(np.sin(np.interp(rd - lout * x, cm, theta)) ** 2)
            lout = min(stop, lin * s1 * mass[1] / (s2 * mass[0]))
        if lout <= 0.0:
            continue
        # Difference of two chord directions about the common tangent.
        # For either arm x is the distance from the join divided by the arm length.
        var1 = lin * np.mean(np.interp(rd + x * lin, cm, power) * (1 - x) ** 2)
        var2 = lout * np.mean(np.interp(rd - x * lout, cm, power) * (1 - x) ** 2)
        v = var1 + var2
        # First azimuthal harmonic of a smeared annular image. Treat the number
        # of independent receivers as no greater than total capped PE.
        hit = np.array([len(np.unique(indices[F[:, j] > 1.0e-10])) for j in (a, b)])
        N = np.maximum(1.0, np.minimum(w, hit))
        opt = 2.0 * np.sum(
            (
                0.020**2
                + (1.925**2 + 2.0**2)
                / np.maximum(10.0, np.array([edge["L_in_cm"], edge["L_out_cm"]])) ** 2
            )
            / N
        )
        z = angle**2 / max(1.0e-15, v + opt)
        z0 = angle**2 / max(1.0e-15, v)
        # Conservative lower limit uses the 1D radial uncertainty at nonzero angle.
        out.append(
            dict(
                left=a,
                right=b,
                score=edge["score"],
                theta_in=float(ti),
                theta_out=float(to),
                turn=float(angle),
                length=lin,
                out_cm=float(lout),
                ke=float(np.interp(rd, cm, ke)),
                sigma=float(np.sqrt(v)),
                optical=float(np.sqrt(opt)),
                radius2=float(z),
                mcs2=float(z0),
                continuous=bool(abs(ti - to) < np.sqrt(2.0) * 0.020),
                n_eff=float(sum(N)),
            )
        )
    return out


def should_pool(test, rule):
    if not test["continuous"]:
        return False
    radius = test["radius2"]
    if rule == "mcs":
        return test["mcs2"] < 2.0 * np.log(20.0)
    if rule == "joint":
        return radius < 2.0 * np.log(20.0)
    if rule == "weak":
        return radius < 2.0 * np.log(5.0)
    if rule == "bic":
        return radius < 2.0 * np.log(test["n_eff"])
    lower = np.sqrt(radius) * (1.0 - 1.0 / test["score"])
    if rule == "lower":
        return lower < 1.0
    if rule == "both":
        return lower < 1.0 and radius < 2.0 * np.log(20.0)
    raise ValueError(rule)


def regroup(F, b, records, rule):
    drop = set(t["right"] for t in records if should_pool(t, rule))
    if not drop:
        return F, b, []
    assert b and b not in drop and 0 not in drop
    keep = [j for j in range(F.shape[1]) if j not in drop]
    G = F[:, keep].copy()
    j = keep.index(b)
    G[:, j] += F[:, sorted(drop)].sum(1)
    assert np.allclose(G.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
    return G, j, sorted(drop)
