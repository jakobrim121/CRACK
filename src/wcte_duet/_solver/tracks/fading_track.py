"""Reconstruct an independent charged track from the as-yet unassigned light.
Seed the axes using a decelerating source, not a constant-opening circle.
Allow both muon and pion fading below the analysis margin as backgrounds.
The incident column is immutable. Kinetic energies come from fitted range.
"""

from wcte_duet.settings import minimum_pmts
from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from ..beam.beam_kink import water
from .short_path import basis
from ..views.network_view import neighbors, unit
from ..beam.range_tail import material
from ..beam.unbroken import measure as primary
from .channel_track import M, P, ceiling, shower, strength
from .edge_track import rays, chart, module, DSP
from ..views.radiance_view import COEF, GAIN, PORT, cap
from ..ring_geometry import N, H
from ..decay.two_body_flight import lookup


@lru_cache(3)
def response(sp):
    R, V, T, E, edge = material(sp)
    return R, V, T, np.gradient(T, R), E + lookup(M.get(sp, 105.6583755))[1][0], edge


def transport(Rays, U, r0, length, sp):
    # Integrate separately up to and beyond the analysis margin, taking the
    # local Jacobian at the closest ray in each of the two intervals.
    R, V, T, dT, E, edge = response(sp)
    r, v, d, inc, n, p, c = Rays
    rg = np.asarray(r0)[:, None]
    q = np.atleast_2d(U)
    denom = q @ N.T
    wall = np.min(np.divide(c, denom, out=np.full_like(denom, 1.0e6), where=denom > 1.0e-8), 1)
    L = np.maximum(0.0, np.minimum(length, np.minimum(r0, wall)))[:, None]
    K = np.minimum(L, np.maximum(0.0, rg - edge))
    z = q @ r.T
    rho = np.sqrt(np.maximum(1.0e-7, d * d - z * z))
    m = q @ n.T

    def offset(s):
        return np.arctan2(rho, z - s) - np.interp(rg - s, R, T)

    def segment(a, b, left, right):
        if np.all(b <= a):
            return np.zeros_like(z)
        s = a + (b - a) * np.clip(-left / np.maximum(right - left, 1.0e-9), 0.0, 1.0)
        for _ in range(2):
            D = np.maximum(1.0, rho * rho + (z - s) ** 2)
            s = np.clip(s - offset(s) / (rho / D + np.interp(rg - s, R, dT)), a, b)
        D = np.maximum(1.0, rho * rho + (z - s) ** 2)
        mu = cap((inc + s * m) / np.sqrt(D))
        dac = rho / D + np.interp(rg - s, R, dT)
        peak = COEF * mu * np.sin(np.interp(rg - s, R, T)) / (2.0 * np.pi * (D + 100.0) * dac)
        f = s * (z - s) / D
        var = (
            0.020**2
            + (1.925**2 + 3.0**2) / D
            + (np.interp(rg, R, V) - np.interp(rg - s, R, V)) * (1.0 + f + f * f / 3.0)
        )
        sig = np.sqrt(np.maximum(1.0e-10, var))
        return peak * np.maximum(0.0, ndtr(right / sig) - ndtr(left / sig))

    g = offset(0.0)
    h = offset(K)
    f = offset(L)
    return segment(0.0, K, g, h), segment(K, L, h, f), K[:, 0], L[:, 0], np.interp(r0, R, E)


@lru_cache(3)
def profiles(sp):
    # A directional vote is a line integral over an emitting trajectory.
    # Use the detector scale for the initial scan only. Actual PMT distances
    # and orientation enter the finite fit, including every quiet channel.
    R, V, T, _, E, edge = response(sp)
    sample = np.array([0.0, 4.0, 10.0, 22.0, 48.0]) + edge
    u = (np.arange(64) + 0.5) / 64.0
    # Index by chord on the unit sphere to avoid acos near the forward pole.
    a = 2.0 * np.arcsin(0.5 * u)
    forms = []
    for L in sample:
        s = np.linspace(0.0, min(L, 30.0), 33)[1:, None] - min(L, 30.0) / 64.0
        g = np.arctan2(135.0 * np.sin(a), 135.0 * np.cos(a) - s) - np.interp(L - s, R, T)
        sig = np.sqrt(0.045**2 + np.interp(L, R, V) - np.interp(L - s, R, V))
        f = (np.sin(np.interp(L - s, R, T)) * np.exp(-0.5 * (g / sig) ** 2) / sig).sum(0)
        forms.append(f / np.sqrt(1.0e-9 + f @ (f * np.sin(a))))
    return sample, np.vstack(forms)


def seeds(Rays, sp, grid, votes):
    used = votes > 1.0e-10
    if used.sum() < minimum_pmts():
        return
    w = votes[used]
    V = Rays[1][used]
    hist = []
    for j in range(0, len(grid), 256):
        a = grid[j : j + 256] @ V.T
        ix = np.minimum(64, (64.0 * np.sqrt(np.maximum(0.0, 2.0 - 2.0 * a))).astype(int))
        rows = ix + 65 * np.arange(len(a))[:, None]
        h = np.bincount(rows.ravel(), weights=np.tile(w, len(a)), minlength=65 * len(a))
        hist.append(h.reshape(len(a), 65)[:, :64])
    hist = np.vstack(hist)
    sample, kernel = profiles(sp)
    prob = hist @ kernel.T
    u = []
    ranges = []
    for _ in range(6):
        j, k = np.unravel_index(prob.argmax(), prob.shape)
        if prob[j, k] <= 0.0:
            break
        u.append(grid[j])
        ranges.append(sample[k])
        prob[grid @ grid[j] > np.cos(0.19), :] = 0.0
    if not u:
        return
    return np.array(u), np.array(ranges)


def fit(Rays, sp, axis, ki, beam, y, B, grid, votes):
    s = seeds(Rays, sp, grid, votes)
    if s is None:
        return
    U, seed = s
    R, V, T, dT, E, edge = response(sp)

    # Use the heaviest recoil to give the direct track its largest available energy.
    # A low-energy continuation from another source may be present regardless.
    def bound(u):
        k = ceiling(ki, u @ axis, M[beam], M[sp], 16.0 * P)
        return np.interp(k, E, R)

    def refine(had):
        best = None

        def probe(u, rg, L):
            nonlocal best
            if had:
                rg = np.minimum(np.maximum(edge + 0.05, rg), bound(u))
                L = np.where(L >= rg - 0.25, rg, np.maximum(1.0, L))
            else:
                rg = np.clip(rg, 0.5, edge)
                L = rg
            A, D, vis, dist, k = transport(Rays, u, rg, L, sp)
            ll, amp = strength(A + D, y, B, 0.8, 1.2)
            if had:
                ll[vis < 1.0] = -1.0e8
            i = int(np.argmax(ll))
            if ll[i] > 0.0 and (best is None or ll[i] > best[0]):
                best = (
                    ll[i],
                    u[i],
                    rg[i],
                    dist[i],
                    k[i],
                    amp[i],
                    vis[i],
                    A[i] * amp[i],
                    D[i] * amp[i],
                )

        if had:
            r = np.vstack(
                [
                    seed,
                    edge + np.full((3, len(U)), 1.0) * np.array([5.0, 14.0, 36.0])[:, None],
                    seed,
                    np.full(len(U), edge + 40.0),
                ]
            )
            L = r.copy()
            L[-2:] = np.array([6.0, 9.0])[:, None]
            probe(np.tile(U, (len(r), 1)), r.ravel(), L.ravel())
        else:
            probe(U, np.full(len(U), edge), np.full(len(U), edge))
        if best is None:
            return
        J = np.vstack((np.eye(4), -np.eye(4)))
        if not had:
            J = J[J[:, 3] == 0.0]
        for step in (0.075, 0.05, 0.035, 0.025, 0.015, 0.010):
            _, u, rg, L, *_ = best
            a = unit(u + (step * J[:, :2]) @ chart(u))
            r = rg + np.maximum(20.0, rg) * step * 3.0 * J[:, 2]
            l = np.where(
                (rg - L < 0.25) & (J[:, 3] == 0.0),
                r,
                L + np.maximum(14.0, L) * step * 3.0 * J[:, 3],
            )
            probe(a, r, l)
        return best

    return refine(True), refine(False), U


def compare(Rays, x, beam, axis, ki, y, B, votes, grid, mod):
    cands = []
    nulls = []
    directions = []
    for sp in ["pion"] if beam == "pion" else ["proton", "pion"]:
        z = fit(Rays, sp, axis, ki, beam, y, B, grid, votes)
        if z is None:
            continue
        a, b, U = z
        if a:
            cands.append((sp, a))
        if b:
            nulls.append((b[0], sp, b[-1]))
        directions.extend(U[:3])
    if not cands:
        return
    sp, best = max(cands, key=lambda t: t[1][0])
    ll, u, rg, L, k, amp, length, A, D = best
    K = Rays[1]
    # Allow an independent low-energy pion or muon at each proposed axis.
    # Account for the final light of an existing charged line as a separate null.
    U = np.vstack([u, directions])
    for s in ["muon", "pion"]:
        m = response(s)[-1]
        r = np.full(len(U), m)
        _, a, *_ = transport(Rays, U, r, r, s)
        score, scale = strength(a, y, B, 0.8, 1.2)
        j = int(score.argmax())
        nulls.append((score[j], s, a[j] * scale[j]))
    bg = max(nulls, key=lambda t: t[0])
    e = shower(Rays, U, x, y, B)
    lph, ph = (e[0], e[-1]) if e else (0.0, np.zeros_like(y))
    l0, name, t = max(
        [bg, (lph, "electron", ph), (0.0, "empty", np.zeros_like(y))], key=lambda item: item[0]
    )
    delta = (y * np.log((A + D + B) / (B + t)) + t - A - D) / DSP
    gain = (y * np.log1p((A + D) / B) - A - D) / DSP
    assert abs(delta.sum() - (ll - l0)) < 1.0e-4

    def held(z):
        return z.sum() - np.bincount(mod, weights=z).max()

    phi = K @ chart(u).T
    az = np.floor(np.arctan2(phi[:, 0], phi[:, 1]) * (4.0 / np.pi)).astype(int) % 8
    sector = np.bincount(az, weights=delta, minlength=8)
    C = A + D + B
    early = A / C
    late = D / C
    rest = t / (B + t)
    observed = y * early
    row = dict(
        axis=u.tolist(),
        species=sp,
        r0=rg,
        cm=L,
        emitting=length,
        k=k,
        ki=ki,
        angle=np.degrees(np.arccos(np.clip(u @ axis, -1.0, 1.0))),
        amp=amp,
        earlier=A.sum(),
        trailing=D.sum(),
        observed=observed.sum(),
        observed_low=y @ late,
        effective=np.minimum(1.0, observed).sum(),
        predicted=(-np.expm1(-A)).sum(),
        hard=(early > 0.5).astype(float) @ (y > 1.0e-10),
        score=ll,
        difference=delta.sum(),
        null=name,
        tail=bg[0],
        em=lph,
        held=held(delta),
        gain=held(gain),
        area=(sector > 0.0).sum(),
        broad=delta.sum() - np.max(sector + np.roll(sector, 1)),
        fading=L >= rg - 0.25,
        displaced=bool(e and e[2] > 0.0),
    )
    return row, np.column_stack((early, late, rest))


def measure(Z, beam, times):
    if beam not in M or not Z["beam_column"]:
        return
    g = Z["groups"]
    F = g["fractions"]
    q = g["charges"]
    ids = g["pmt_ids"]
    b = Z["beam_column"]
    if len(np.unique(ids[F[:, 0] > 1.0e-10])) < minimum_pmts():
        return
    base = primary(Z, beam, times)
    if not base:
        return
    t = base[0]
    z = t["cut"]
    anchor = Z.get("candidate") or Z.get("first_vertex")
    if not anchor and (
        t["delta"] <= np.log(19.0) or z["score"] - t["ambient"]["score"] <= np.log(19.0)
    ):
        return
    x = np.array(anchor["vertex_cm"] if anchor else z["xyz"]) - PORT
    if np.max(N @ (x + PORT) - H) > 0.001:
        return
    p, n, rev, *_ = water(beam)
    ix = rev[ids]
    rays0 = rays(p, n, x)
    axis = np.array(z["tangent"])
    d0 = float(axis @ (x + PORT - np.array(z["xyz"])))
    r, e, _ = lookup(M[beam])
    ki = np.interp(z["rg"] - max(0.0, z["length"] + d0), r, e)

    def pool(v):
        return np.bincount(ix, weights=v, minlength=len(p))

    y = pool(q * F[:, 0] / GAIN)
    if y.sum() < 12.0:
        return
    claimed = pool(q * (1.0 - F[:, 0]) / GAIN)
    grid, wide = basis(beam)
    K = neighbors(beam)
    B = 0.55 * (wide @ y) + (0.45 * y.sum() + 1.0) / len(y) + 0.05 * (K @ claimed)
    tof = np.asarray(times)[g["input_indices"]] - 1.388 * rays0[2][ix] / 29.9792458
    i = tof.argsort()
    q0 = np.minimum(2.0, q) * F[:, b]
    res = tof - tof[i[np.searchsorted(q0[i].cumsum(), 0.5 * q0.sum())]]
    width = (1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355**2 + 0.5**2
    prob = 0.95 * np.exp(-0.5 * res * res / width) / np.sqrt(2.0 * np.pi * width) + 0.05 / 15.0
    # Competing prompt and uniform times. For repeated pulses use one effective
    # factor on the integrated channel based on its unallocated charge.
    mult = pool(q * F[:, 0] * (0.5 + 0.5 / (15.0 * prob)) / GAIN)
    B *= np.divide(mult, y, out=np.ones_like(y), where=y > 0.0)
    votes = pool(np.minimum(2.0, q) * F[:, 0]) / np.sqrt(0.05 + B)
    hit = compare(rays0, x, beam, axis, ki, y, B, votes, grid, module(beam))
    if not hit:
        return
    a, U = hit
    Y = F[:, 0:1] * U[ix]
    assert np.isfinite(Y).all() and Y.min() >= 0.0 and (Y[:, :2].sum(1) - F[:, 0]).max() < 1.0e-9
    a.update(
        source=anchor["source"] if anchor else "independent",
        vertex=x.tolist(),
        shift=d0,
        total=y.sum(),
        change=t["delta"],
        free=len(np.unique(ids[F[:, 0] > 1.0e-10])),
    )
    return a, Y
