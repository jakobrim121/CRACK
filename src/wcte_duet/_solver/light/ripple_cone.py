"""Search for cones in the distribution of hits within individual modules.
The pulse magnitude is set aside in the initial directional likelihood.
The observed charge remains in the later compatibility check.
Use only unassigned light in the standard time window.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from functools import lru_cache
from .margin_circle import (
    DSP,
    GAIN,
    H,
    M,
    N,
    P,
    PITCH,
    PORT,
    SAT,
    assess,
    ceiling,
    chart,
    contrast,
    edge,
    eligible,
    incoming,
    lookup,
    module,
    neighbors,
    rays,
    seeds,
    theta,
    unit,
    water,
)
from ..tracks.parallax_track import electron, weighted, X0
from .photon_residue import fields
from ..sharing.pe_sharing import config, posterior
from ..sharing.secondary_budget import occupancy


def hit_support(i, q, f, size):
    # Posterior probability that this tube has an unassigned photon.
    n = q / GAIN
    p = (1.0 - np.clip(f, 0.0, 1.0)) ** np.maximum(1.0, n)
    small = (n < 13.0) & (f > 1.0e-8) & (f < 1.0 - 1.0e-8)
    if small.any():
        a = posterior(q[small])
        p[small] = np.sum(a * (1.0 - f[small, None]) ** np.arange(1, a.shape[1] + 1), 1)
    out = np.ones(size)
    np.multiply.at(out, i, np.clip(p, 0.0, 1.0))
    return 1.0 - out


def null_rate(K, h, known):
    # Two neighbourhood averages without the central PMT. The charge
    # in a very bright shower cannot spill infinitely far in hit space.
    middle = np.asarray(K.multiply(K.T).sum(1)).ravel()
    local = np.maximum(0.0, K @ (K @ h) - middle * h) / np.maximum(0.01, 1.0 - middle)
    occ = np.clip(0.8 * local + 0.2 * h.mean(), 0.001, 0.99)
    return -np.log1p(-occ) / (1.0 - config()["miss_one_photon"]) + 0.025 * (K @ known)


def evaluate(A, y, B):
    # P(silent) at all prompt PMTs with the single and double photon
    # threshold model. Fractional observations use expected log score.
    r = config()["miss_one_photon"]
    d = 0.5 * (config()["miss_two_photons"] - r * r)

    def logmiss(Z):
        return -(1.0 - r) * Z + np.log1p(d * Z * Z * np.exp(-r * Z))

    base = logmiss(B)
    opt = logmiss(B + A)
    return (1.0 - y) * (opt - base) + y * np.log(np.expm1(opt) / np.expm1(base))


def strength(A, y, B, lo, hi):
    # Maximize the leading-thinning likelihood by bisection. Evaluate
    # the calibrated two-photon correction in the decision comparisons.
    on = y > 1.0e-8
    u = 1.0 - config()["miss_one_photon"]
    H = A[:, on] * u
    w = y[on]
    z = u * B[on]
    tot = A.sum(1) * u
    l = np.full(len(A), lo, float)
    h = np.full(len(A), hi, float)
    for _ in range(7):
        t = 0.5 * (l + h)
        direction = (H / (-np.expm1(-H * t[:, None] - z))) @ w > tot
        l[direction] = t[direction]
        h[~direction] = t[~direction]
    x = 0.5 * (l + h)
    active = H * x[:, None]
    value = (np.log(np.expm1(-z - active) / np.expm1(-z)) + active) @ w - x * tot
    return np.where(tot * x >= 3.0, value, -1.0e8), x


def photon(R, U, seed, y, B):
    idx = seed > 1.0e-9
    w = seed[idx] / seed.sum()
    z = U @ R[0][idx].T
    rho = np.sqrt(np.maximum(1.0e-8, R[2][idx] ** 2 - z * z))
    depth = z - rho / np.tan(SAT)
    start = weighted(depth, w, 0.12)
    finish = weighted(depth, w, 0.85)
    flight = np.maximum(0.0, start)
    length = np.clip(finish - flight, 4.0, 2.0 * X0)
    best = None

    def probe(u, d, L, g):
        nonlocal best
        A, trav = electron(R, u, d, L, g)
        ell, amp = strength(A, y, B, 0.2, 2.5)
        i = int(ell.argmax())
        if ell[i] > 0.0 and (best is None or ell[i] > best[0]):
            best = (ell[i], u[i], d[i], trav[i], g[i], amp[i], A[i] * amp[i])

    # A range of scattering powers is required for unequal conversions.
    for s in [0.0, 0.5, 1.0]:
        g = np.full(len(U) * 3, s)
        probe(
            np.tile(U, (3, 1)),
            np.r_[flight, np.zeros(len(U)), np.maximum(0.0, flight - 0.5 * length)],
            np.r_[length, np.clip(finish, 6.0, 2.0 * X0), length * 1.5],
            g,
        )
    if best is None:
        return
    direction = np.vstack((np.eye(4), -np.eye(4)))
    for step in (0.12, 0.06, 0.06, 0.03, 0.03, 0.015, 0.0075):
        _, u, d, L, g, amp, r = best
        ds = step * max(50.0, float(w @ R[2][idx]))
        angles = unit(u + step * direction[:, :2] @ chart(u))
        probe(
            angles,
            np.maximum(0.0, d + ds * direction[:, 2]),
            np.clip(L + ds * direction[:, 3], 1.0, 3.0 * X0),
            np.full(8, g),
        )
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


def direct(R, dirs, rads, beam, ki, axis, y, B):
    # Translate the fitted mean angular radius to the opening at the
    # origin, profiling the initial kinetic energy and radiation length.
    champion = None
    for sp in (beam, "pion" if beam == "proton" else "proton"):
        mass = M[sp]
        low = lookup(mass)[1][0] + 30.0
        minimum = theta(mass, low)

        def scan(u, op, distance):
            nonlocal best
            maxe = ceiling(ki, u @ axis, M[beam], mass, 16.0 * P)
            upper = theta(mass, np.maximum(maxe, low))
            op = np.clip(op, minimum, upper)
            S, _, _, L, _, _ = edge(R, u, op, distance, sp)
            score, amp = strength(S, y, B, 0.8, 1.2)
            score[maxe < low] = -1.0e9
            j = score.argmax()
            if score[j] > 0.0 and (best is None or score[j] > best[0]):
                best = score[j], u[j], op[j], L[j], amp[j] * S[j], sp, amp[j], maxe[j]

        best = None
        u = np.repeat(dirs, 6, axis=0)
        r = np.repeat(rads, 6)
        L = np.tile(np.array([4.0, 9.0, 18.0, 32.0, 18.0, 1.0e4]), len(dirs))
        a = r + np.tile([0.012, 0.025, 0.05, 0.085, 0.13, 0.105], len(dirs))
        scan(u, a, L)
        if not best:
            continue
        J = np.vstack((np.eye(4), -np.eye(4)))
        for step in (0.055, 0.030, 0.018, 0.010, 0.006, 0.003):
            _, u, op, L, *_ = best
            scan(
                unit(u + step * J[:, :2] @ chart(u)),
                op + step * J[:, 2],
                np.maximum(
                    1.0, L + step * (J[:, 3] * max(65.0, 4.0 * L) + J[:, 2] * min(120.0, 4.0 * L))
                ),
            )
        if champion is None or champion[0] < best[0]:
            champion = best
    return champion


# Multiscale contrast conditioned on total light per module. Use only
# the module probabilities at this stage, not the existing ring directions.
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit


@lru_cache(1)
def views():
    i = np.arange(4096) + 0.5
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    z = i / 2048.0 - 1.0
    r = np.sqrt(1.0 - z * z)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def condition(h, P, mod):
    # Free intercept in the Bernoulli logit for each module.
    base = -np.expm1(-np.clip(P, 1.0e-6, 20.0) * 0.93)
    log = np.log(base) - np.log1p(-base)

    def count(x):
        return np.bincount(mod, weights=x)

    observed = count(h)
    n = count(np.ones(len(h)))
    lo = np.full(len(n), -48.0)
    hi = -lo
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        few = count(expit(log + mid[mod])) < observed
        lo = np.where(few, mid, lo)
        hi = np.where(few, hi, mid)
    b = expit(log + (0.5 * (lo + hi))[mod])
    b = np.where(observed[mod] < 1.0e-8, 0.0, np.where((n - observed)[mod] < 1.0e-8, 1.0, b))
    return h - b, b * (1.0 - b)


def maxima(R, mod, h, P):
    excess, var = condition(h, P, mod)
    valid = np.flatnonzero(var > 1.0e-9)
    if len(valid) < 12:
        return []
    V = R[1][valid].astype(np.float32)
    E = excess[valid]
    W = var[valid]
    # Rank the full sphere at multiple scales, then evaluate the exact
    # projected variance after removing the nuisance mean in each module.
    band = 0.026
    nb = 35
    U = views()
    candidates = []
    for start in range(0, len(U), 256):
        v = U[start : start + 256].astype(np.float32)
        d = v @ V.T
        ix, j = np.where(d > np.cos(band * (nb - 1)))
        bins = ix * nb + np.minimum(
            nb - 1, (np.arccos(np.clip(d[ix, j], -1.0, 1.0)) / band).astype(int)
        )

        def sums(w):
            return np.bincount(bins, weights=w[j], minlength=nb * len(v)).reshape(len(v), nb)

        A = sums(E)
        B = sums(W)
        for width in (1.15, 2.1):
            z = gaussian_filter1d(A, width, axis=1, mode="constant") * (np.sqrt(2 * np.pi) * width)
            denom = gaussian_filter1d(B, width / np.sqrt(2.0), axis=1, mode="constant") * (
                np.sqrt(np.pi) * width
            )
            score = z / np.sqrt(1.0 + denom)
            k = np.argmax(score[:, 4:30], axis=1) + 4
            g = score[np.arange(len(v)), k]
            for b in np.argsort(-g)[:15]:
                if g[b] > 0.0:
                    candidates.append((g[b], start + b, (k[b] + 0.5) * band, width * band))
    take = []
    for score, i, a, w in sorted(candidates, reverse=True):
        v = U[i]
        if any(v @ t > 0.998 and abs(a - b) < 0.05 for t, b, q in take):
            continue
        take.append((v, a, w))
        if len(take) == 48:
            break
    if not take:
        return []
    Z = np.vstack([x for x, a, w in take])
    op = np.array([a for x, a, w in take])
    width = np.array([w for x, a, w in take])
    for sigma in (0.065, 0.041, 0.029):
        # A signed contrast is used for seeding. The local plane fit uses
        # positive hit excesses so its covariance is positive semidefinite.
        g = np.arccos(np.clip(V @ Z.T, -1.0, 1.0)) - op
        m = np.maximum(E, 0.0)[:, None] * np.exp(-0.5 * (g / sigma) ** 2)
        mass = m.sum(0)
        t = m / np.maximum(mass, 1.0e-10)
        p = t.T @ V
        cov = (t.T @ (V[:, :, None] * V[:, None, :]).reshape(len(V), 9)).reshape(-1, 3, 3) - p[
            :, :, None
        ] * p[:, None, :]
        e, b = np.linalg.eigh(cov)
        a = b[:, :, 0]
        a[(a * Z).sum(1) < 0] *= -1.0
        Z = unit(0.3 * Z + 0.7 * a)
        op = np.arccos(np.clip((p * Z).sum(1), -1.0, 1.0))
    pool = []
    total = np.bincount(mod, weights=var)
    for i, z in enumerate(Z):
        if not 0.1 < op[i] < 0.79:
            continue
        F = np.exp(-0.5 * ((np.arccos(np.clip(R[1] @ z, -1.0, 1.0)) - op[i]) / width[i]) ** 2)
        hold = np.bincount(mod, weights=var * F) / np.maximum(1.0e-10, total)
        r = F - hold[mod]
        info = np.sqrt(1.0 + (r * r) @ var)
        delta = np.bincount(mod, weights=r * excess)
        complete = np.sqrt(np.clip(2.0 * e[i, 1] / max(0.01, np.sin(op[i]) ** 2), 0.0, 1.0))
        value = (delta.sum() - delta.max()) * complete / info
        if value > 0.0:
            pool.append((float(value), z, op[i]))
    picks = []
    for val, u, a in sorted(pool, key=lambda z: -z[0]):
        if any(u @ z > 0.997 and abs(a - b) < 0.08 for _, z, b in picks):
            continue
        picks.append((val, u, a))
        if len(picks) >= 8:
            break
    return picks


def search(R, x, beam, axis, ki, y, B, seed, charge, Q, pool):
    mod = module(beam)
    if not pool:
        return
    dirs = np.stack([u for _, u, a in pool])
    rads = np.array([a for _, u, a in pool])
    candidate = direct(R, dirs, rads, beam, ki, axis, y, B)
    if not candidate:
        return
    val, u, op, L, S, sp, amp, lim = candidate
    ix = np.argmax(dirs @ u)

    k = M[sp] * (1.0 / np.sqrt(max(1.0e-9, 1.0 - (1.0 / (1.344 * np.cos(op))) ** 2)) - 1.0)
    visible = min(L, eligible(op, sp))
    if visible <= 0.1:
        return
    A, g, s, _, _, blur = edge(R, u, op, L, sp)
    assert np.allclose(A[0] * amp, S)
    # The last 30 MeV of radiation still enters the exposure calculation.
    C = np.minimum(edge(R, u, op, visible, sp)[0][0] * amp, S)
    ix0 = S / (B + S)
    off = C / (B + S)
    taken = y * off
    if np.minimum(1.0, taken).sum() < 8:
        return

    def compare(null):
        return evaluate(S, y, B) - evaluate(null, y, B)

    def scores(null, k):
        t = compare(null)
        a, b, c = contrast(t, y, mod)
        return {k: a, k + "_held": b, k + "_pull": c}

    cloud = blur(0.10)[0]
    cloud *= S.sum() / max(0.001, cloud.sum())

    # Profile lower-energy endpoints, the continuation of the incoming
    # track and both sharp and extended conversion alternatives.
    def best(A):
        ll, r = strength(A, y, B, 0.4, 1.6)
        j = np.argmax(ll)
        return r[j] * A[j]

    quiet = []
    V = np.vstack((u, dirs[ix], axis))
    for name in ("pion", "proton"):
        energy = lookup(M[name])[1][0] + np.array([15.0, 30.0])
        a = theta(M[name], energy)
        T = edge(R, np.repeat(V, 2, axis=0), np.tile(a, len(V)), 1.0e4, name)[0]
        quiet.extend(T)
    tail = best(np.asarray(quiet))
    op0 = float(theta(M[beam], ki))
    if op0 <= 0.0:
        return
    T = edge(R, axis, op0, np.array([4.0, 10.0, 25.0, 80.0, 1.0e4]), beam)[0]
    continuation = best(T)
    mask = seed * ix0
    if mask.sum() < 4.0:
        return
    U = u[None, :]
    e = photon(R, U, mask, y, B)
    v = shower(R, U, x, y, B)
    E = e[-1] if e else np.zeros_like(y)
    A = v[-1] if v else np.zeros_like(y)
    # A conditional score on the footprint itself. Distinct tubes
    # spanning the cone, including its less illuminated side.
    V = R[1] @ chart(u).T
    phi = np.arctan2(V[:, 1], V[:, 0])

    def harmonic(mass):
        p = mass / max(0.01, mass.sum())
        return np.array(
            [p @ np.cos(phi), p @ np.sin(phi), p @ np.cos(2.0 * phi), p @ np.sin(2.0 * phi)]
        )

    diff = harmonic(taken) - harmonic(C)
    cells = np.bincount(mod, weights=np.minimum(1.0, taken))
    sectors = np.bincount(
        np.floor((phi + np.pi) * 4 / np.pi).astype(int) % 8,
        weights=np.minimum(1.0, taken),
        minlength=8,
    )
    info = assess(x + PORT, axis, u, np.degrees(op0), np.degrees(op), disks=False, pitch_cm=PITCH)
    f = dict(
        sp=sp,
        ki=ki,
        ko=k,
        maxe=lim,
        op=np.degrees(op),
        length=L,
        visible=visible,
        amp=amp,
        angle=info["angle_deg"],
        pitch=info["score"],
        wall=info["L_out_cm"],
        axis=u.tolist(),
        index=int(ix),
        seed=pool[ix][0],
        sites=np.minimum(1.0, taken).sum(),
        charge=taken.sum(),
        light=C.sum(),
        kept=C.sum() / max(0.001, S.sum()),
        tail_pe=tail.sum(),
        em_pe=E.sum(),
        gamma_pe=A.sum(),
        ambient=B.sum(),
        observed=y.sum(),
        complete=np.linalg.norm(harmonic(taken)[:2]),
        deviation=np.linalg.norm(diff),
        modules=(cells >= 1.0).sum(),
        held_sites=cells.sum() - cells.max(),
        sectors=(sectors >= 1.0).sum(),
        decay=e[2] if e else None,
    )
    for tag, alt in [
        ("gain", 0.0),
        ("core", E),
        ("cloud", cloud),
        ("gamma", A),
        ("tail", tail),
        ("straight", continuation),
    ]:
        f.update(scores(alt, tag))
        v = (charge * np.log((Q + S) / (Q + alt)) + alt - S) / DSP
        a, b, c = contrast(v, charge, mod)
        f.update({"pe_" + tag: a, "pe_" + tag + "_held": b, "pe_" + tag + "_pull": c})
    # If an electron explains the leading pattern, include it explicitly
    # as a nuisance and search the residual occupancy for a second cone.
    return f, C, S, E if f["core"] < f["gamma"] else A


def retry(R, x, beam, axis, ki, h, P, seed, y, B):
    mod = module(beam)
    pool = maxima(R, mod, h, P)
    if not pool:
        return
    choices = []
    for scope in (pool[:1], pool[1:]):
        if not scope:
            continue
        trial = search(R, x, beam, axis, ki, h, P, seed, y, B, scope)
        if trial is None:
            continue
        r, c, s, e = trial
        r.update(removed=0.0, runner=False, leader=r["gain"], previous_axis=r["axis"])
        choices.append((r, c, s, np.zeros_like(y)))
        if min(r["core"], r["gamma"]) < 0.0 and e.sum() >= 5.0:
            other = search(R, x, beam, axis, ki, h, P + e, seed * np.exp(-0.93 * e), y, B + e, pool)
            if other is not None:
                t, u, v, _ = other
                t.update(removed=e.sum(), runner=True, leader=r["gain"], previous_axis=r["axis"])
                choices.append((t, u, v, e))
    for r, c, s, e in choices:
        # The local pattern is conditioned on the same number of hits
        # whatever the absolute brightness of a module. Compare its
        # optimized Bernoulli likelihood for this candidate and its null.
        predicted = np.clip(h - condition(h, P + e + s, mod)[0], 1.0e-10, 1.0 - 1.0e-10)
        baseline = np.clip(h - condition(h, P + e, mod)[0], 1.0e-10, 1.0 - 1.0e-10)
        loc = h * np.log(predicted / baseline) + (1.0 - h) * np.log(
            (1.0 - predicted) / (1.0 - baseline)
        )
        r["local"], r["local_held"], r["local_pull"] = contrast(loc, h, mod)

    def quality(z):
        r = z[0]
        return min(r["seed"], np.sqrt(2.0 * max(0.0, r["local_held"]))) + min(
            0.0, r["core"], r["gamma"], r["tail"], r["straight"]
        )

    if choices:
        return max(choices, key=quality)


def _tube_retry(R, x, beam, axis, ki, h, P, seed, y, B):
    mod = module(beam)
    trial = search(R, x, beam, axis, ki, h, P, seed, y, B, seeds(R[1], mod, seed))
    if trial is None:
        return
    r, c, s, e = trial
    r.update(removed=0.0, runner=False, leader=r["gain"], previous_axis=r["axis"])
    Q = np.zeros_like(y)
    if min(r["core"], r["gamma"]) >= 0.0 or e.sum() < 5.0:
        return r, c, s, Q
    z = P + e
    second = seed * np.exp(-0.93 * e)
    other = search(R, x, beam, axis, ki, h, z, second, y, B + e, seeds(R[1], mod, second))
    if other is not None:
        t, u, v, _ = other

        def better(a):
            return min(a["core"], a["gamma"], a["tail"], a["straight"], a["gain"])

        if better(t) > better(r):
            t.update(removed=e.sum(), runner=True, leader=r["gain"], previous_axis=r["axis"])
            return t, u, v, e
    return r, c, s, Q


def _measure(Z, beam, times, F, b, propose):
    if beam == "muon" or not b or F.shape[1] > 4:
        return
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    grey = F[:, 0]
    w = np.minimum(q, 2.0)
    if (grey @ w) < 15.0 or len(np.unique(ids[grey > 1.0e-9])) < minimum_pmts():
        return
    a = incoming(Z, beam, times)
    if not a:
        return
    cut = a[0]["cut"]
    axis = unit(np.array(cut["tangent"]))
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.max(N @ (x + PORT) - H) > 0.00001:
        return
    shift = axis @ (x + PORT - np.array(cut["xyz"]))
    r, k, _ = lookup(M[beam])
    ki = float(np.interp(cut["rg"] - max(0.0, cut["length"] + shift), r, k))
    if ki < k[0] + 30.0:
        return
    p, n, rev, *_ = water(beam)
    i = rev[ids]
    mod = module(beam)
    R = rays(p, n, x)
    K = neighbors(beam)

    def add(s):
        return np.bincount(i, weights=s, minlength=len(p))

    y = add(q * grey / GAIN)
    if np.minimum(1.0, y).sum() < minimum_pmts():
        return
    known = add(q * (1.0 - grey) / GAIN)
    B = 0.5 * (K @ (K @ y)) + 0.045 * (K @ known) + (0.12 * y.sum() + 1.0) / len(y)
    t = np.asarray(times)[g["input_indices"]] - R[2][i] * (1.388 / 29.9792458)
    live = w * F[:, b]
    order = t.argsort()
    mid = t[order[np.searchsorted(live[order].cumsum(), 0.5 * live.sum())]]
    dt = t - mid
    wt = 0.25 + 0.75 * np.exp(-0.5 * (dt / 1.8) ** 2)
    tmap = hit_support(i, q, grey, len(y))
    P = null_rate(K, tmap, known)
    seed = add(grey * w * wt) / np.maximum(0.01, add(grey * w))
    seed *= np.maximum(0.0, tmap - (-np.expm1(-P * 0.93))) / np.sqrt(0.03 + P)
    u = propose(R, x, beam, axis, ki, tmap, P, seed, y, B)
    if not u:
        return
    note, C, S, nuisance = u
    P = P + nuisance
    # Two competing noise models, first in PE space then the occupied
    # area. Keep the fitted signal independent of either reassignment.
    off = C / (B + S + nuisance)
    primary = C / (P + S)
    for repeat in range(8):
        rest = y * B / (B + S + nuisance)
        B = 0.5 * (K @ (K @ rest)) + 0.045 * (K @ known) + (0.12 * rest.sum() + 1.0) / len(y)
    B += nuisance
    after = C / (B + S)
    Y = grey[:, None] * np.column_stack((off[i], primary[i], after[i]))
    c = w * Y[:, 2]
    m = max(0.001, c.sum())
    note.update(
        tag=b,
        groups=F.shape[1] - 1,
        shift=shift,
        vertex=(x + PORT).tolist(),
        with_vertex=bool(vertex),
        active=bool(Z.get("candidate")),
        time=c @ np.clip(dt, -5.0, 5.0) / m,
        rms=np.sqrt(c @ np.minimum(12.0, dt * dt) / m),
        mass=m,
        known=c @ ((K @ known)[i]) / m,
        pe_observed=y.sum(),
        pe_assigned=y @ after,
        pull_pe=(y @ after - C.sum()) / np.sqrt(1.0 + DSP * C.sum()),
    )
    assert Y.min(initial=0.0) >= -1.0e-10 and np.max(Y - grey[:, None]) < 1.0e-8
    expect, sigma, prob = occupancy(i, q, Y[:, 2])
    note.update(expect=expect, sigma=sigma, qualify=prob)
    mass = add(c) / m
    overlap = []
    reuse = []
    for j in range(1, F.shape[1]):
        h = add(w * F[:, j])
        h /= max(0.0001, h.sum())
        a = np.minimum(np.bincount(mod, weights=mass), np.bincount(mod, weights=h)).sum()
        if j == b:
            note["incident_overlap"] = a
        else:
            overlap.append(a)
            reuse.append(h @ (S / (S + B)))
    note.update(overlap=max([0.0] + overlap), fraction=max([0.0] + reuse))
    return note, Y


def measure(Z, beam, times, F, b):
    """Find a secondary from the relative pattern within a module."""
    return _measure(Z, beam, times, F, b, retry)


def measure_tubes(Z, beam, times, F, b):
    """Seed from active and silent PMTs across the full detector."""
    return _measure(Z, beam, times, F, b, _tube_retry)
