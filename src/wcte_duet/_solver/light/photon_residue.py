"""Jointly profiled electromagnetic conversion fields at the reconstructed vertex.
Use the equal-sign mean of the existing analytic electron transport tables,
two equal-energy particles per conversion, and a neutral-pion mass constraint.
This is a competing interpretation of light. It does not discard EM groups from
the inclusive return. Units cm, MeV and photoelectrons.
"""

from pathlib import Path
from functools import lru_cache
import numpy as np
from numba import njit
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


@njit(cache=True)
def angular_flux(distance, projection, flight, aperture, inside, grid, density):
    """Interpolate the cascade angular density at each receiver.

    The calibration uses uniformly spaced direction cosines. Predict a
    bracket from the step, then check the actual knots before interpolating.
    This keeps the definition valid at the ends and at rounded grid points.
    Avoid a temporary angle matrix and a binary search per PMT.
    """
    nr, nc = distance.shape
    result = np.zeros((nr, nc))
    last = len(grid) - 1
    inverse_step = last / (grid[last] - grid[0])
    slopes = (density[1:] - density[:-1]) / (grid[1:] - grid[:-1])
    for j in range(nr):
        if not inside[j]:
            continue
        for i in range(nc):
            d = distance[j, i]
            mu = (projection[j, i] - flight[j]) / d
            if mu <= grid[0]:
                value = density[0]
            elif mu >= grid[last]:
                value = density[last]
            elif np.isnan(mu):
                value = mu
            else:
                k = min(last - 1, int((mu - grid[0]) * inverse_step))
                while grid[k] > mu:
                    k -= 1
                while grid[k + 1] <= mu:
                    k += 1
                value = density[k] + slopes[k] * (mu - grid[k])
            result[j, i] = COEF * aperture[j, i] * value / (d * d + 100.0)
    return result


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
        ap = cap((ell * rad - proj) / d)
        flux = angular_flux(d, dir0, length, ap, inside, cos, D[layer])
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
    # Keep complementary directions. In the initial screen the strongest
    # photon can contribute several nearly identical maxima. Account for
    # overlap and reserve a candidate for each seed direction.
    eps = 1.0e-12
    if len(i0) > 96:
        affinity = np.sqrt(A / total[:, None])
        overlap = affinity @ affinity.T
        value = (meta[i0, 0] + meta[j0, 0]) * (1.0 - overlap[i0, j0] ** 2)
        top = set(np.argsort(-value)[:48])
        for j in range(len(A)):
            t = np.flatnonzero((i0 == j) | (j0 == j))
            if t.size:
                top.add(int(t[np.argmax(value[t])]))
        t = sorted(top)
        i0 = i0[t]
        j0 = j0[t]
    # One conversion and the two-conversion alternative each profile the
    # pedestal strength. Reconstructed candidates and residual light have
    # one shared PE budget. Parameter values are positive intensities.
    pedestal = base.sum()

    def solve(I, J=None):
        a = np.maximum(0.1, meta[I, 1])
        c = np.zeros_like(a) if J is None else np.maximum(0.1, meta[J, 1])
        l = np.full(len(a), 0.5)
        X = D0[I]
        Y = np.zeros_like(X) if J is None else D0[J]
        x0 = total[I]
        y0 = np.ones_like(a) if J is None else total[J]
        for _ in range(10):
            x = X * a[:, None]
            z = Y * c[:, None]
            inv = C[None, :] / (l[:, None] + x + z)
            a = np.clip((x * inv).sum(1) / x0, 0.05, 6.0)
            if J is not None:
                c = np.clip((z * inv).sum(1) / y0, 0.05, 6.0)
            l = np.clip(l * inv.sum(1) / pedestal, 0.02, 1.0)
        v = (
            np.log(l[:, None] + X * a[:, None] + Y * c[:, None]) @ C
            - x0 * a
            - y0 * c
            + (1.0 - l) * pedestal
        )
        return v, a, c, l

    alone, aa, _, ped1 = solve(np.arange(len(A)))
    v, a, c, l = solve(i0, j0)
    E1 = a * meta[i0, 4]
    E2 = c * meta[j0, 4]
    mass = np.sqrt(2.0 * E1 * E2 * (1.0 - co[i0, j0]))
    # Fix E1 E2 at the exact mass relation. Update the ratio at each
    # expectation step by solving N1 - N2 = mu1 - mu2 at fixed product.
    adjust = MASS / np.maximum(mass, eps)
    ai = a * adjust
    ci = c * adjust
    product = ai * ci * total[i0] * total[j0]
    X = D0[i0]
    Y = D0[j0]
    for _ in range(8):
        x = X * ai[:, None]
        w = Y * ci[:, None]
        inv = C[None, :] / (l[:, None] + x + w)
        diff = ((x - w) * inv).sum(1)
        a0 = 0.5 * (diff + np.sqrt(diff * diff + 4.0 * product))
        ai = a0 / total[i0]
        ci = product / np.maximum(a0, eps) / total[j0]
        l = np.clip(l * inv.sum(1) / pedestal, 0.02, 1.0)
    val = (
        np.log(l[:, None] + X * ai[:, None] + Y * ci[:, None]) @ C
        - total[i0] * ai
        - total[j0] * ci
        + (1.0 - l) * pedestal
    )
    scan = 3.0 * np.log(max(1.0, m)) + np.log(len(val))
    j = int(np.argmax(val))
    u = i0[j]
    t = j0[j]
    ll = val[j] - max(0.0, alone.max())
    mult = np.array([ai[j], ci[j]])
    A2 = A[[u, t]] * mult[:, None]
    rates = A2.sum(0)
    halo = (np.asarray(soft)[[u, t]] * mult[:, None]).sum(0)
    fit_mixed = l[j] * base + rates
    ypart = A2 / fit_mixed
    single = int(np.argmax(alone))
    ray = A[single] * aa[single]
    test = ypart.sum(0)
    tail = halo / fit_mixed
    coverage = (ypart @ F[:, 0]) / np.maximum(1.0, ypart @ y)
    sites = ypart @ (-np.expm1(-y))
    info = dict(
        mass=mass[j],
        scale=adjust[j],
        e1=ai[j] * meta[u, 4],
        e2=ci[j] * meta[t, 4],
        gain=ll,
        balance=val[j] - max(v),
        score=ll - scan,
        unc=max(v) - max(0.0, alone.max()) - scan,
        empty=alone.max(),
        single=aa[single] * meta[single, 4],
        pedestal=l[j],
        angle=np.degrees(np.arccos(np.clip(co[u, t], -1, 1))),
        min_area=sites.min(),
        grey_min=min(coverage),
        grey_max=max(coverage),
        clock1=meta[u, 3],
        clock2=meta[t, 3],
        sources=len(A),
        origin=z["source"] if z else "profile",
    )
    # Check the mass formula from both energies and their angular separation.
    assert abs(2.0 * info["e1"] * info["e2"] * (1.0 - co[u, t]) - MASS**2) < 1.0e-4
    # Predict the local portion of unallocated intensity attributable to this
    # pair. Keep the core separate from the broader daughter population.
    left = K @ (F[:, 0] * (1.0 - tail))
    allfree = K @ (F[:, 0] * (1.0 - test))
    projected = K @ halo
    direct_pair = K @ (rates - halo)
    unassigned = K @ F[:, 0]

    display = np.zeros((n, G.shape[1]))
    np.add.at(display, i, np.minimum(2.0, q)[:, None] * G)
    rows = []
    for s in Z["secondary_evidence"]:
        j = s["j"]
        a = F[:, j]
        w = a / max(1.0e-10, a.sum())
        local = K @ a
        # Exclude the group's own measured brightness from the denominator
        # when testing whether the predicted shower replaces that group.
        lhs = w @ (rates / (rates + local + 1.0e-9))
        area = display[:, j] / display[:, j].sum()
        correction = dict(
            unexplained=area @ left,
            without=area @ allfree,
            predicted=area @ projected,
            difference=area @ np.maximum(0.0, unassigned - projected),
            foreground=area @ direct_pair,
            grey=area @ unassigned,
            signal=area @ (K @ display[:, j]),
            peak_core=w @ ((rates - halo) / (local + rates - halo + 1.0e-9)),
        )
        rows.append(
            dict(
                j=j,
                **correction,
                major=w @ test,
                halo=w @ tail,
                one=w @ (ray / (ray + ped1[single] * base)),
                peak=max(ypart @ w),
                smooth=lhs,
                direct=w @ ((rates - halo) / fit_mixed),
                preshower=w @ (rates / (high + rates + 1.0e-9)),
            )
        )
    return rows, info
