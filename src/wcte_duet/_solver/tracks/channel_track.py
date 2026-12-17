"""Generate finite hadron candidates on recoil surfaces before optical fitting.
Compare their light with a displaced electromagnetic source. For busy events
let a second displaced source share the same PE. All lengths in cm, energies
in MeV. No beam momentum, labels or event identity are inputs.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .edge_track import edge, rays, chart, module, DSP
from ..light.photon_residue import fields, X0
from ..beam.beam_kink import water
from ..beam.unbroken import measure as incoming
from ..views.radiance_view import GAIN, PORT, weighted
from ..views.network_view import neighbors, unit
from .held_track import seeds
from ..decay.two_body_flight import PION, theta, lookup
from ..ring_geometry import N, H

P = 938.27208816
M = {"pion": PION, "proton": P}


def ceiling(ki, cos, mi, mo, target):
    # (initial four-vector - outgoing four-vector)^2 = residual mass^2.
    # Approximate residual by net baryon number, no binding or Fermi motion.
    # Return the higher outgoing momentum, or -1 for no physical upper root.
    mr = target + (mi == P) * P - (mo == P) * P
    W = ki + mi + target
    pi = np.sqrt(ki * (ki + 2.0 * mi))
    v = pi * np.clip(cos, -1.0, 1.0)
    A = 0.5 * (mi * mi + 2.0 * (ki + mi) * target + target**2 + mo * mo - mr * mr)
    D = W * W - v * v
    disc = A * A - mo * mo * D
    po = (A * v + W * np.sqrt(np.maximum(0.0, disc))) / D
    E = np.hypot(mo, po)
    ok = (disc >= 0.0) & (po > 0.0) & (A + po * v > 0.0) & (W - E >= mr - 1.0e-7)
    return np.where(ok, E - mo, -1.0)


def strength(A, y, B, lo, hi):
    on = y > 1.0e-9
    a = A[:, on] / B[on]
    w = y[on]
    s = A.sum(1)
    x = np.ones(len(A))
    for _ in range(8):
        t = x[:, None] * a
        x = np.clip((t / (1.0 + t) @ w) / np.maximum(1.0e-12, s), lo, hi)
    ll = (np.log1p(x[:, None] * a) @ w - s * x) / DSP
    return np.where(s * x >= 5.0, ll, -1.0e8), x


def project(R, u, sp, parent, ki, axis, hydrogen, fraction, length):
    mi, mo = M[parent], M[sp]
    end = ceiling(ki, u @ axis, mi, mo, np.where(hydrogen, P, 16.0 * P))
    low = lookup(mo)[1][0] + 30.0
    ko = low + fraction * (end - low)
    opening = theta(mo, np.maximum(ko, low))
    field, _, _, dist, t, _ = edge(R, u, opening, length, sp)
    field[end <= low] = 0.0
    return field, ko, end, dist, t


def hadron(R, U, seed, sp0, ki, axis, y, B):
    # Search both outgoing masses before comparing, keeping all hypotheses
    # at or below the kinematic ceiling. H is the elastic same-species branch.
    _, v, d, *_ = R
    mask = seed > 1.0e-9
    w = seed[mask] / seed[mask].sum()
    ang = np.arccos(np.clip(U @ v[mask].T, -1.0, 1.0))
    inner = weighted(ang, w, 0.08)
    dist = w @ d[mask]
    best = None
    for sp in (sp0, "proton" if sp0 == "pion" else "pion"):
        lower = lookup(M[sp])[1][0] + 30.0
        if np.max(ceiling(ki, U @ axis, M[sp0], M[sp], 16.0 * P)) <= lower:
            continue

        def probe(u, h, frac, L):
            nonlocal best
            A, ko, lim, ran, op = project(R, u, sp, sp0, ki, axis, h, frac, L)
            log, amp = strength(A, y, B, 0.80, 1.20)
            i = int(log.argmax())
            if log[i] > 0.0 and (best is None or log[i] > best[0]):
                best = (
                    log[i],
                    u[i],
                    bool(h[i]),
                    frac[i],
                    ran[i],
                    sp,
                    amp[i],
                    ko[i],
                    lim[i],
                    op[i],
                    amp[i] * A[i],
                )

        h = np.array([True, False, False, False] if sp == sp0 else [False, False, False])
        f = np.array([1.0, 1.0, 0.65, 0.30] if sp == sp0 else [1.0, 0.65, 0.30])
        hist = np.tile(h, len(U))
        frac = np.tile(f, len(U))
        u = np.repeat(U, len(h), axis=0)
        end = ceiling(ki, u @ axis, M[sp0], M[sp], np.where(hist, P, 16.0 * P))
        op = theta(M[sp], lower + frac * np.maximum(0.0, end - lower))
        L = dist * np.sin(np.maximum(0.025, op - np.repeat(inner, len(h)))) / np.sin(op)
        prior = best
        best = None
        probe(
            np.tile(u, (2, 1)), np.tile(hist, 2), np.tile(frac, 2), np.r_[L, np.full(len(L), 1.0e4)]
        )
        if best is not None:
            delta = np.vstack((np.eye(4), -np.eye(4)))
            for step in (0.1, 0.05, 0.05, 0.025, 0.025, 0.0125, 0.00625):
                _, u0, isH, f0, l0, _, _, _, _, t0, _ = best
                axes = unit(u0 + (step * delta[:, :2]) @ chart(u0))
                L = np.maximum(1.0, l0 + delta[:, 2] * step * dist / max(0.2, np.sin(t0)))
                fraction = np.clip(f0 + delta[:, 3] * 3.0 * step, 0.0, 1.0)
                hh = np.full(8, isH) & (fraction == 1.0)
                # Switch recoil surface and excitation together if necessary.
                if isH:
                    hh[-2:] = False
                    e = ceiling(ki, u0 @ axis, M[sp0], M[sp], 16.0 * P)
                    fraction[-2:] = np.clip(
                        (best[7] - lower) / max(1.0e-5, e - lower)
                        + np.array([1.0, -1.0]) * 3.0 * step,
                        0.0,
                        1.0,
                    )
                probe(axes, hh, fraction, L)
        if prior is not None and (best is None or prior[0] > best[0]):
            best = prior
    return best


def shower(R, U, x, y, B):
    # Two electron/positron transport components. A variation of their
    # relative brightness covers conversions with a more compact core.
    p = R[5]
    n = R[4]
    best = None

    def probe(u, offset, E):
        nonlocal best
        e, soft = fields(x, p, n, u, offset, E)
        A = np.vstack([e, np.maximum(0.0, e - 0.75 * soft)])
        log, a = strength(A, y, B, 0.1, 6.0)
        j = int(log.argmax())
        i = j % len(u)
        if log[j] > 0.0 and (best is None or log[j] > best[0]):
            best = (log[j], u[i], offset[i], E, a[j], j >= len(u), A[j] * a[j])

    for energy in (60.0, 150.0, 330.0):
        off = np.array([0.0, 0.5, 1.0, 2.0]) * X0
        probe(np.repeat(U, len(off), axis=0), np.tile(off, len(U)), energy)
    if best is None:
        return
    V = np.vstack((np.eye(3), -np.eye(3)))
    for step in (0.14, 0.07, 0.07, 0.035, 0.0175, 0.009):
        _, u, depth, en, _, _, _ = best
        probe(
            unit(u + (step * V[:, :2]) @ chart(u)),
            np.maximum(0.0, depth + 140.0 * step * V[:, 2]),
            en,
        )
    return best


def shared(a, b, y, B, free):
    # Profile both amplitudes again with the leading EM field as a nuisance.
    x = z = 1.0
    sy = a.sum()
    st = b.sum()
    for _ in range(14):
        ratio = y / (B + x * a + z * b)
        x = np.clip(x * (ratio @ a) / max(1.0e-9, sy), *((0.0, 3.0) if free else (0.8, 1.2)))
        z = np.clip(z * (ratio @ b) / max(1.0e-9, st), 0.0, 2.0)
    return x * a, z * b


def assess(R, x, mod, seed, y, B, signal, parent, ki, axis):
    sel = seed > 1.0e-9
    if sel.sum() < minimum_pmts() or seed.sum() < 8.0:
        return
    U = seeds(R[0], sel, seed[sel] / seed.sum())
    if U is None:
        return
    h = hadron(R, U, seed, parent, ki, axis, y, B)
    if h is None:
        return
    ll, u, hydrogen, f, dist, sp, amp, k, lim, op, H1 = h
    ph = shower(R, U, x, y, B)
    if ph is None:
        return
    le, v, flight, e, a, compact, E1 = ph

    def improve(t, s):
        return (y * np.log((B + t) / (B + s)) - t + s) / DSP

    def robust(z):
        return float(z.sum() - np.bincount(mod, weights=z).max())

    first = improve(H1, E1)
    assert abs(first.sum() - ll + le) < 0.0001
    # Refit the residual direction after allowing the EM light on the
    # same modules. Compare two photons to a photon with a charged track.
    left = seed * B / (B + E1)
    U2 = seeds(R[0], sel, left[sel] / left.sum()) if left.sum() > 1.0 else None
    alt = np.vstack((u, v, U[0])) if U2 is None else np.vstack((u, v, U2[0], U2[2]))
    other = shower(R, alt, x, y, B + E1)
    if other:
        T1, T2 = shared(other[-1], E1, y, B, True)
        null = T1 + T2
    else:
        null = E1
    # Refine simultaneous direct hypothesis whenever the optical null
    # contains a bright conversion capable of displacing the leading track.
    orig = h
    if le > np.log(19.0) and left.sum() > 5.0:
        trial = hadron(R, alt, seed, parent, ki, axis, y, B + E1)
        if trial is not None:
            V1, V2 = shared(trial[-1], E1, y, B, False)
            D1, D2 = shared(H1, E1, y, B, False)
            if improve(V1 + V2, D1 + D2).sum() > 0.0:
                h = trial
    ll, u, hydrogen, f, dist, sp, amp, k, lim, op, direct = h
    D, W = shared(direct, E1, y, B, False)
    gain = improve(D + W, null)
    alone = improve(D + W, W)
    assigned = y * D / (B + D + W)
    power = assigned.sum()
    if power < 8.0:
        return
    overlap = np.minimum(signal, assigned)
    # Intrinsic contrast against the same track with extra 8 degree
    # angular diffusion, keeping its integrated intensity and companion.
    _, g, w, _, _, band = edge(R, u, op, dist, sp)
    cloud = band(np.deg2rad(8.0))[0]
    sharp = improve(D + W, cloud * D.sum() / max(1.0e-9, cloud.sum()) + W)
    outside = (g[0] > 0.0) & (g[0] < 2.0 * w[0])
    inside = (g[0] <= 0.0) & (g[0] > -2.0 * w[0])

    def shape(a):
        return 0.98 * a / max(1.0e-9, a.sum()) + 0.02 / len(a)

    source = signal * np.log(shape(D) / shape(null)) / DSP
    note = dict(
        material=sp,
        hydrogen=hydrogen,
        fraction=f,
        angle=np.degrees(np.arccos(np.clip(u @ axis, -1.0, 1.0))),
        theta=np.degrees(op),
        axis=u.tolist(),
        length=dist,
        projected=dist * np.sin(op),
        opening_KE=k,
        limit=lim,
        signal=signal.sum(),
        pred=D.sum(),
        normal=amp * D.sum() / max(direct.sum(), 1.0e-8),
        owned=power,
        matched=overlap.sum() / signal.sum(),
        purity=overlap.sum() / power,
        sites=np.minimum(1.0, assigned).sum(),
        shared=np.minimum(1.0, overlap).sum(),
        first=np.minimum(1.0, overlap[inside]).sum(),
        onset=sharp[inside].sum(),
        outer=sharp[outside].sum(),
        contrast=sharp.sum(),
        edge=robust(sharp),
        individual=first.sum(),
        initial=robust(first),
        evidence=gain.sum(),
        stable=robust(gain),
        companion=W.sum(),
        photons=null.sum(),
        necessity=alone.sum(),
        held=robust(alone),
        own=source.sum(),
        local=robust(source),
        changed=h is not orig,
        em_score=le,
        em_flight=flight,
        em_energy=e,
        compact=compact,
        em_amplitude=a,
    )
    return note, D / (B + D + W)


def measure(Z, beam, times):
    if beam == "muon" or not Z["secondary_evidence"]:
        return
    W = Z["baseline"]
    g = W["groups"]
    F = g["fractions"]
    b = W["beam_column"]
    if not b:
        return
    a = incoming(Z, beam, times)
    if not a:
        return
    note = a[0]["cut"]
    p, n, rev, *_ = water(beam)
    ids = g["pmt_ids"]
    q = g["charges"]
    ix = rev[ids]
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else note["xyz"]) - PORT
    if np.any(N @ (x + PORT) > H + 0.001):
        return
    # Recalculate incoming range at the nearest point along the fitted
    # tangent. An independently reconstructed vertex can shift the endpoint.
    axis = np.array(note["tangent"])
    shift = axis @ (x + PORT - np.array(note["xyz"]))
    r, E, _ = lookup(M[beam])
    ki = np.interp(note["rg"] - max(0.0, note["length"] + shift), r, E)
    R = rays(p, n, x)
    K = neighbors(beam)
    mod = module(beam)

    def pool(x):
        return np.bincount(ix, weights=x, minlength=len(p))

    y = pool(q * np.maximum(0.0, 1.0 - F[:, b]) / GAIN)
    rows = []
    masks = []
    for s in Z["secondary_evidence"]:
        j = s["j"]
        signal = pool(q * F[:, j] / GAIN)
        seed = pool(np.minimum(2.0, q) * F[:, j])
        other = np.maximum(0.0, y - signal)
        back = 0.9 * (K @ other) + (0.1 * other.sum() + 1.0) / len(y)
        z = assess(R, x, mod, seed, y, back, signal, beam, ki, axis)
        if not z:
            continue
        v, mask = z
        rows.append(dict(j=j, linked=s["path"], immediate=s["immediate"], **v))
        masks.append(mask[ix])
    if rows:
        Y = np.column_stack(masks)
        assert np.isfinite(Y).all() and Y.min() >= 0.0 and Y.max() <= 1.0
        return dict(rows=rows, vertex=x.tolist(), ke=ki, shift=shift), Y
