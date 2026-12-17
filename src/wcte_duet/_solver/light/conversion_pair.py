"""Coupled electromagnetic conversion fields at the reconstructed vertex.
Use the equal-sign mean of the existing analytic electron transport tables,
two equal-energy particles per conversion, and a neutral-pion mass constraint.
This is a competing interpretation of light. It does not discard EM groups from
the inclusive return. Units cm, MeV and photoelectrons.
"""

from pathlib import Path
from functools import lru_cache
import numpy as np
from ..beam.beam_kink import water
from ..beam.beam_profile import profile
from ..views.network_view import neighbors, unit
from ..views.radiance_view import PORT, COEF, GAIN, cap
from ..ring_geometry import N, H

MASS = 134.9768
X0 = 36.08


@lru_cache(1)
def table():
    here = Path(__file__).resolve().parents[1]
    path = here / "optics/reviews/electron_cascade_table_v1.npz"
    with np.load(path, allow_pickle=False) as d:
        return d["energies"], d["angles"], d["emission"].mean(0), d["shifts"].mean(0)


def emissions(E):
    energies, cos, density, shift = table()
    # Distances and the radiating integral in the table are in mm.
    e = max(1.0, E / 2 - 0.511)
    i = np.clip(energies.searchsorted(e), 1, len(energies) - 1)
    f = np.clip((e - energies[i - 1]) / (energies[i] - energies[i - 1]), 0.0, 1.0)
    D = 0.2 * ((1.0 - f) * density[i - 1] + f * density[i]) * max(1.0, e / energies[-1])
    L = 0.1 * ((1.0 - f) * shift[:, i - 1] + f * shift[:, i])
    return cos, D, L


@lru_cache(20)
def preset(E):
    return emissions(E)


def fields(x0, p, norm, U, flight, E):
    cos, D, S = preset(E)
    # Every direction represents a photon from x0. Its daughters start
    # at a shared conversion site, with a direct and a diffuse component.
    V = p - x0
    dir0 = U @ V.T
    d2 = np.sum(V * V, 1)
    rad = U @ norm.T
    proj = np.sum(V * norm, 1)
    rates = 0.0
    diffuse = 0.0
    for layer in range(2):
        length = flight + max(0.0, S[0, layer])
        inside = np.max((x0 + PORT + U * length[:, None]) @ N.T - H, axis=1) <= 0.0
        ell = length[:, None]
        d = np.sqrt(np.maximum(1.0, d2[None, :] - 2 * ell * dir0 + ell * ell))
        ca = (dir0 - ell) / d
        ap = cap((ell * rad - proj) / d)
        flux = COEF * ap * np.interp(ca, cos, D[layer]) / (d * d + 100.0)
        flux *= inside[:, None]
        rates = rates + flux
        if layer == 1:
            diffuse = flux
    return rates, diffuse


def proposal(Z, beam):
    W = Z["baseline"]
    b = W["beam_column"]
    g = W["groups"]
    G = g["fractions"]
    q = g["charges"]
    ids = g["pmt_ids"]
    if beam == "muon" or not b or W["count"] < 2:
        return [], None
    z = Z.get("candidate") or Z.get("first_vertex")
    if z:
        x0 = np.array(z["vertex_cm"]) - PORT
    else:
        x0 = np.array([0.0, 0.0, profile(ids, q, G[:, [0, b]], beam)[1][0]])
    if (N @ (x0 + PORT) > H + 0.001).any():
        return [], None
    p, norm, rev, *_ = water(beam)
    i = rev[ids]
    n = len(p)

    def pool(w):
        return np.bincount(i, weights=w, minlength=n)

    F = np.zeros((n, G.shape[1]))
    np.add.at(F, i, (q / GAIN)[:, None] * G)
    y = np.maximum(0.0, F.sum(1) - F[:, b])
    m = y.sum()
    if m < 60.0:
        return [], None
    K = neighbors(beam)
    seed = F[:, 0]
    D = unit(p - x0)
    # Measured secondary groups, unallocated light and the remainder opposite
    # each group are direction seeds. Refresh orientations with one angular step.
    dirs = []
    for a in [*F[:, [j for j in range(1, G.shape[1]) if j != b]].T, seed, y]:
        if a.sum() < 12:
            continue
        u = unit(a @ D)
        dirs.append(u)
        w = np.maximum(0.0, y - a)
        if w.sum() >= 12:
            dirs.append(unit(w @ D))
    if not dirs:
        return [], None
    U = []
    for v in dirs:
        if v @ v < 0.98 or any(v @ l > 0.997 for l in U):
            continue
        U.append(v)
    if not U:
        return [], None
    # Additional apex seeds from broad residual concentrations. This permits
    # an undetected second photon, while a single conversion remains the null.
    w = K @ y
    for _ in range(3):
        v = D[w.argmax()]
        l = D @ v
        V = unit((w * np.maximum(0.0, l - 0.35)) @ D)
        if V @ V > 0.98 and all(V @ u < 0.997 for u in U):
            U.append(V)
        w = w * np.clip((0.98 - l) / 0.5, 0.0, 1.0)
    U = np.array(U)
    A = unit(np.cross(U, np.eye(3)[np.argmin(abs(U), axis=1)]))
    B = np.cross(U, A)
    phi = np.arange(6)[:, None, None] * np.pi / 3.0
    off = A * np.cos(phi) + B * np.sin(phi)
    U = np.vstack([U] + [(np.cos(t) * U + np.sin(t) * off).reshape(-1, 3) for t in (0.16, 0.36)])
    used = y > 1.0e-10
    # Compare against a shared pedestal. The measured neighbouring field
    # used here competes with replacing part of that same field in the fit.
    high = K @ y
    base = 0.5 * (K @ high) + 0.5 * m / n + 1.0 / n
    C = y[used]
    B0 = base[used]

    def one(A):
        sums = A.sum(1)
        M = A[:, used] / B0
        a = np.ones(len(M))
        for _ in range(5):
            R = M * a[:, None]
            a = np.clip((R / (1.0 + R) @ C) / np.maximum(sums, 0.001), 0.2, 4.0)
        score = np.log1p(M * a[:, None]) @ C - a * sums
        return score, a

    allfields = []
    allmeta = []
    soft = []
    # A coarse transport sweep, followed by a joint amplitude fit.
    for E in (60.0, 150.0, 330.0):
        for t in (0.0, 0.5 * X0, 1.5 * X0):
            ell = np.full(len(U), t)
            M, L = fields(x0, p, norm, U, ell, E)
            val, a = one(M)
            valid = np.flatnonzero((M.sum(1) > 8.0) & (val > 0.0))
            order = valid[np.argsort(-val[valid])]
            chosen = []
            for j in order:
                if any(U[j] @ U[k] > 0.96 for k in chosen):
                    continue
                chosen.append(j)
                allmeta.append([val[j], a[j], j, t, E])
                allfields.append(M[j])
                soft.append(L[j])
                if len(chosen) == 6:
                    break
    if len(allfields) < 2:
        return [], None
    A = np.array(allfields)
    meta = np.array(allmeta)
    vectors = U[meta[:, 2].astype(int)]
    # All pairs compete at the same origin. Exclude duplicate directions.
    co = vectors @ vectors.T
    i0, j0 = np.where(np.triu(co < np.cos(0.16), 1))
    if not len(i0):
        return [], None
    D0 = A[:, used] / B0
    total = A.sum(1)

    def fit_pairs(i0, j0):
        first = D0[i0]
        second = D0[j0]
        I = total[i0]
        J = total[j0]
        a = meta[i0, 1].copy()
        b = meta[j0, 1].copy()
        for _ in range(6):
            x = a[:, None] * first
            z = b[:, None] * second
            inv = C[None, :] / (1.0 + x + z)
            a = np.clip((x * inv).sum(1) / I, 0.2, 4.0)
            b = np.clip((z * inv).sum(1) / J, 0.2, 4.0)
        val = np.log1p(a[:, None] * first + b[:, None] * second) @ C - I * a - J * b
        return a, b, val

    # Only a bounded number of joint refinements. Seed by the two independent fits.
    if len(i0) > 96:
        t = np.argsort(-meta[i0, 0] - meta[j0, 0])[:96]
        i0, j0 = i0[t], j0[t]
    a, c, v = fit_pairs(i0, j0)
    E1 = a * meta[i0, 4]
    E2 = c * meta[j0, 4]
    mass = np.sqrt(2.0 * E1 * E2 * (1.0 - co[i0, j0]))
    # Treat a missing common calibration as a nuisance. This is a diagnostic
    # response bracket, not an externally measured mass resolution.
    adjust = MASS / np.maximum(mass, 1.0e-6)
    x = D0[i0] * a[:, None]
    y2 = D0[j0] * c[:, None]
    val = np.log1p((x + y2) * adjust[:, None]) @ C - adjust * (a * total[i0] + c * total[j0])
    scan = 3.0 * np.log(max(1.0, m)) + np.log(len(val))
    j = int(np.argmax(val))
    u = i0[j]
    t = j0[j]
    ll = val[j] - meta[:, 0].max()
    # Conditional component posterior at the constrained solution.
    mult = adjust[j] * np.array([a[j], c[j]])
    A2 = A[[u, t]] * mult[:, None]
    rates = A2.sum(0)
    halo = (np.asarray(soft)[[u, t]] * mult[:, None]).sum(0)
    fit_mixed = base + rates
    ypart = A2 / fit_mixed
    single = int(np.argmax(meta[:, 0]))
    ray = A[single] * meta[single, 1]
    test = ypart.sum(0)
    tail = halo / fit_mixed
    # Angular support diagnostics for both photons. A mass-compatible pair
    # must explain more than one measured region.
    coverage = (ypart @ F[:, 0]) / np.maximum(1.0, ypart @ y)
    sites = ypart @ (-np.expm1(-y))
    info = dict(
        mass=mass[j],
        scale=adjust[j],
        e1=E1[j] * adjust[j],
        e2=E2[j] * adjust[j],
        gain=ll,
        balance=val[j] - max(v),
        score=ll - scan,
        unc=max(v) - meta[:, 0].max() - scan,
        empty=meta[:, 0].max(),
        single=meta[single, 1] * meta[single, 4],
        angle=np.degrees(np.arccos(np.clip(co[u, t], -1, 1))),
        min_area=sites.min(),
        grey_min=min(coverage),
        grey_max=max(coverage),
        clock1=meta[u, 3],
        clock2=meta[t, 3],
        sources=len(A),
        origin=z["source"] if z else "profile",
    )
    rows = []
    for s in Z["secondary_evidence"]:
        j = s["j"]
        a = F[:, j]
        w = a / max(1.0e-10, a.sum())
        local = K @ a
        # Exclude the group's own measured brightness from the denominator
        # when testing whether the predicted shower replaces that group.
        lhs = w @ (rates / (rates + local + 1.0e-9))
        rows.append(
            dict(
                j=j,
                major=w @ test,
                halo=w @ tail,
                one=w @ (ray / (ray + base)),
                peak=max(ypart @ w),
                smooth=lhs,
                direct=w @ ((rates - halo) / fit_mixed),
                preshower=w @ (rates / (high + rates + 1.0e-9)),
            )
        )
    return rows, info
