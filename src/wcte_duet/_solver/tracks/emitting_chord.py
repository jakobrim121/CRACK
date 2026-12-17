"""Distinguish one measured bend from two separated scatters.
Every tube is active, including zero charge and unassigned light.
No extra measured cluster is required. Angles rad, lengths cm, energies MeV.
"""

from .linked_bend import Light, grid, PORT, COEF, DSP, M, cap, unit, N, H
from .path_duel import GAIN, water
from ..vertices.shared_vertex import prongs
from ..beam.mass_bend import margin, tables, kinetic, radiant, ceiling, P, theta, towall_cm
from ..views.network_view import neighbors
from ..ring_geometry import assess
import numpy as np

PITCH = 7.9883


def frame(z):
    e = unit(np.cross(z, np.eye(3)[np.argmin(abs(z))]))
    return np.stack((e, np.cross(z, e)))


class Chain(Light):
    """Position continuity is exact at both vertices before linearization.
    Independent entry tangents and scattering-power knots along each track.
    The final track is translated by both upstream rotations.
    """

    def __init__(self, arms, y, X, p, n):
        self.y = y
        self.X = X
        self.p = p
        self.n = n
        self.arms = arms
        k = len(arms)
        sig = [3.0, 3.0]
        out = []
        pts = []

        directions = []

        first = []
        times = []
        keys = []
        center = np.zeros(3)
        dur = 0.0
        for i, (m, r, L, z) in enumerate(arms):
            t, ds, x, op, var = grid(m, r, L)
            g = frame(z)
            pts.append(center + t[:, None] * z)
            center = center + L * z
            directions.append(np.tile(z, (len(t), 1)))
            first.extend([i] * len(t))
            out.append(np.array([t, ds, op, np.repeat(var, 2)]))
            keys.append((i, 0.0, g, len(sig)))
            sig.extend([0.03 if k == 2 or i != 1 else 0.065] * 2)
            for depth, width in zip(x, np.sqrt(var)):
                keys.append((i, depth, g, len(sig)))
                sig.extend([width] * 2)
            T = kinetic(r - t, m)
            dtime = ds * (T + m) / np.sqrt(T * (T + 2.0 * m)) / 29.9792458
            times.extend(dur + dtime.cumsum() - 0.5 * dtime)
            dur += dtime.sum()
        self.flight = np.array(times)
        self.a = np.asarray(first)
        t, ds, op, var = np.concatenate(out, axis=1)
        self.depth = t
        self.ds = ds
        self.op = op
        self.nom = D = np.vstack(directions)
        self.center = c = np.vstack(pts)
        self.scale = np.r_[sig, np.full(k, 0.008)]
        d = len(self.scale)
        V = np.zeros((len(t), 3, d))
        U = np.zeros_like(V)
        V[:, :, :2] = np.eye(3)[:, :2]
        self.prior = np.zeros(d)
        self.prior[2:4] = -frame(arms[0][3]) @ (arms[0][3] - [0.0, 0.0, 1.0])
        for i, x, g, j in keys:
            w = slice(j, j + 2)
            U[(self.a == i) & (t >= x), :, w] = g.T
            dist = np.where(self.a > i, arms[i][2], np.where(self.a == i, t, 0.0))
            V[:, :, w] = np.maximum(0.0, dist - x)[:, None, None] * g.T
        self.V = V
        self.U = U
        rr = np.maximum(0.01, (p * p).sum(1) + (c * c).sum(1)[:, None] - 2.0 * c @ p.T)
        dot = (D @ p.T - (D * c).sum(1)[:, None]) / np.sqrt(rr)
        gap = np.arccos(np.clip(dot, -1.0, 1.0)) - op[:, None]
        w = 0.02**2 + 0.25 * var[:, None] + (1.925**2 + 2.0**2) / rr
        i, j = np.nonzero(abs(gap) < 0.20 + 6.0 * np.sqrt(w))
        self.i = i
        self.j = j
        r = np.sqrt(rr[i, j])
        self.g = gap[i, j]
        self.iv = 1.0 / w[i, j]
        ray = (p[j] - c[i]) / r[:, None]
        sd = np.sqrt(np.maximum(1.0e-10, 1.0 - dot[i, j, None] ** 2))
        self.coeff = (
            ds[i]
            * COEF
            * cap(-(ray * n[j]).sum(1))
            * np.sin(op[i])
            * np.sqrt(self.iv)
            / ((2.0 * np.pi) ** 1.5 * (r * r + 100.0))
        )
        P0 = (dot[i, j, None] * ray - D[i]) / r[:, None] / sd
        Q = (ray - dot[i, j, None] * D[i]) / sd
        lim = np.searchsorted(i, np.arange(len(t) + 1))
        E = np.empty((len(j), d))
        for h0, (lo, hi) in enumerate(zip(lim, lim[1:])):
            E[lo:hi] = P0[lo:hi] @ V[h0] + Q[lo:hi] @ U[h0]
        E[np.arange(len(i)), self.a[i] - k] = 1.0
        self.E = E

    def visible(self, s):
        out = []
        for j, (m, r, L, z) in enumerate(self.arms):
            ok = (self.a == j) & (r - self.depth >= margin(m))
            out.append(self.bin(s["mu"] * ok[self.i]))
        return np.array(out)

    def turns(self, s):
        x = s["x"][:-3]
        c, D = self.split(x)
        turns = []
        k = len(self.arms)
        for i in range(1, k):
            j = np.flatnonzero(self.a == i)[0]
            a = PORT + c[j] - self.depth[j] * D[j]
            if np.max(N @ a - H) > 0.0:
                return
            m, r, L, _ = self.arms[i - 1]
            o, t, _, _ = self.arms[i]
            delta = x[-k:]
            th = theta(m, kinetic(r - L, m)) + delta[i - 1]
            ph = theta(o, kinetic(t, o)) + delta[i]
            if min(th, ph) <= 0.0:
                return
            turns.append(assess(a, D[j - 1], D[j], np.degrees(th), np.degrees(ph), disks=False))
        return turns


def cloud(v, scale):
    g = frame(v)
    pts = [v[None]]
    for angle, n in [
        (min(0.088, 4.0 / scale), 8),
        (min(0.17, 6.0 / scale), 14),
        (min(0.32, 9.0 / scale), 16),
        (min(0.78, 16.0 / scale), 10),
    ]:
        a = (np.arange(n) + 0.5) * (2.0 * np.pi / n)
        pts.append(np.cos(angle) * v + np.sin(angle) * (np.c_[np.cos(a), np.sin(a)] @ g))
    return np.vstack(pts)


def emission(x, v, r, m, d, p, n):
    # One finite track averaged along its length. The exact fit below
    # integrates slices and refits the endpoint and direction.
    center = x + 0.5 * d * v
    rr = np.maximum(
        1.0, (p * p).sum(1)[None] + (center * center).sum(1)[:, None] - 2.0 * center @ p.T
    )
    dist = np.sqrt(rr)
    dot = (v @ p.T - (center * v).sum(1)[:, None]) / dist
    k = np.interp(r - 0.5 * d, tables(m)[0], tables(m)[3])
    delta = np.arccos(np.clip(dot, -1.0, 1.0)) - k[:, None]
    di = np.interp(r, tables(m)[0], tables(m)[3]) - np.interp(r - d, tables(m)[0], tables(m)[3])
    w = 0.034**2 + 8.0 / rr + (np.sin(k)[:, None] * d / dist + di[:, None]) ** 2 / 12.0
    inc = ((n @ center.T).T - (n * p).sum(1)) / dist
    return (
        d
        * COEF
        * cap(inc)
        * np.sin(k[:, None])
        * np.exp(-0.5 * delta**2 / w)
        / ((2.0 * np.pi) ** 1.5 * (rr + 100.0) * np.sqrt(w))
    )


def search(f, q):
    (m, ri, L, u), (o, ro, S, z) = f.arms
    p, n = f.p, f.n
    ix = f.i
    y = f.y
    mu = q["v"]
    pool = []
    # Delay the first departure or advance it along the incident beam.
    # A middle track can also be partly or wholly outside the apparent
    # plane. Its measured tangent determines the second vertex.
    for d in (5.0, 11.0, 21.0, 39.0, 68.0):
        for frac in (0.0, 0.5, 1.0):
            a, b = frac * d, (1.0 - frac) * d
            if L - a < 3.0 or S - b < 4.0 or ro - b < margin(o) + 2.0:
                continue
            h = frac * u + (1.0 - frac) * z
            if np.linalg.norm(h) < 0.01:
                continue
            c = (L - a) * u
            v = cloud(unit(h), d)
            end = c + d * v
            ok = np.max((PORT + end) @ N.T - H, axis=1) < -0.1
            v = v[ok]
            if not len(v):
                continue
            # First-order shortening of the primary and final light.
            remaining = np.where(f.a == 0, L - a - f.depth, f.depth - b)
            loss = np.clip(0.5 - remaining / f.ds, 0.0, 1.0)
            reduced = np.maximum(0.0001, mu - f.bin(loss[ix] * q["mu"]))
            delta = (y @ np.log(reduced / mu) - (reduced - mu).sum()) / DSP
            for hmass in dict.fromkeys((m, o)):
                E0 = kinetic(ri - L + a, m)
                permitted = ceiling(E0, v @ u, m, hmass, 16.0 * P)
                high = radiant(permitted, hmass)
                # Also test nonelastic losses at the first vertex.
                target = ro - b + d if hmass == o else np.inf
                for phase in (0, 1):
                    if phase and not np.isfinite(target):
                        continue
                    middle = high if not phase else np.minimum(high, target + 1.0)
                    valid = middle >= d + margin(hmass)
                    if phase:
                        valid &= high > target + 3.0
                    maxlast = ceiling(kinetic(middle - d, hmass), v @ z, hmass, o, 16.0 * P)
                    rt = radiant(maxlast, o)
                    valid &= rt >= margin(o) + 4.0
                    if not valid.any():
                        continue
                    idx = np.flatnonzero(valid)
                    choice = v[idx]
                    trial = emission(c, choice, middle[idx], hmass, d, p, n) * q["w"][-3]
                    gain = delta + (np.log1p(trial / reduced) @ y - trial.sum(1)) / DSP
                    for i in np.argsort(-gain)[:3]:
                        j = idx[i]
                        direction = v[j]
                        rv = min(ro - b, rt[j])
                        s = min(S - b, rv, towall_cm(PORT + c + d * direction, z)[0])
                        if s < 3.0:
                            continue
                        arms = ((m, ri, L - a, u), (hmass, middle[j], d, direction), (o, rv, s, z))
                        pool.append((gain[i], arms, phase))
    return sorted(pool, key=lambda r: -r[0])


def field_fit(h, r, beam, g, F, b, j, times):
    p, n, rev, *_ = water(beam)
    ix = rev[g["pmt_ids"]]
    q = g["charges"]
    obs = np.asarray(times, dtype=float)[g["input_indices"]]

    def total(frac):
        return np.bincount(ix, weights=q * frac / GAIN, minlength=len(p))

    y = total(F[:, b] + F[:, j] + F[:, 0])
    K = neighbors(beam)
    free = total(F[:, 0])
    X = np.column_stack([np.full(len(y), max(0.002, y.mean())), K @ free + 0.15 * (K @ y)])
    m = M[beam]
    o = M[r["sp"]]
    u = h["u"]
    z = h["z"]
    L, s = r["L"], r["l"]
    rin = radiant(r["ki"], m) + L
    rout = radiant(r["ko"], o)
    if rin - L < margin(m) or rout < margin(o) + 4.0:
        return
    limit = towall_cm(PORT, u)[0]

    def solve(arms):
        f = Chain(arms, y, X, p, n)
        sol = f.optimize(f.scale, steps=9)
        return f, sol

    base = []
    for d in [-PITCH, -0.5 * PITCH, 0.0, 0.5 * PITCH, PITCH]:
        a = L + d
        if not 3.0 < a < limit - 0.25 or rin - a < margin(m):
            continue
        E = ceiling(kinetic(rin - a, m), u @ z, m, o, 16.0 * P)
        tail = min(rout - d, radiant(E, o))
        length = min(s - d, tail, towall_cm(PORT + a * u, z)[0])
        if length < 4.0 or tail < margin(o) + 4.0:
            continue
        for sl in [length, tail]:
            if sl == tail and (
                tail - length < 1.0
                or tail > min(length + margin(o) + 2.0, towall_cm(PORT + a * u, z)[0])
            ):
                continue
            f, t = solve(((m, rin, a, u), (o, tail, sl, z)))
            base.append((t["score"], f, t))
    if not base:
        return
    null, f, t = max(base, key=lambda i: i[0])
    coarse = search(f, t)
    if not coarse:
        return
    keep = []
    trials = []

    def test(arms, seed, phase):
        f0, t0 = solve(arms)
        # Both bends are independent. Penalize a large tangent update for
        # which the ray Jacobian is no longer a reliable approximation.
        if max(abs(t0["x"][4:8])) > 0.20:
            return
        trials.append((t0["score"], f0, t0, seed, phase))

    starters = {}
    for z0 in coarse:
        starters.setdefault(z0[1][1][2], z0)
    for seed, arms, phase in list(starters.values()) + coarse:
        (_, _, a, _), (hm, r0, d, v), _ = arms
        if any(
            hm == mm and abs(d - dd) < 0.4 * d and abs(a - aa) < 0.3 * d and v @ vv > 0.994
            for mm, dd, aa, vv in keep
        ):
            continue
        keep.append((hm, d, a, v))
        test(arms, seed, phase)
        if len(keep) >= 9:
            break
    if not trials:
        return
    best = max(trials, key=lambda a: a[0])
    # Re-center the angular expansion at the fitted middle tangent.
    _, f1, t1, seed, phase = best
    (_, _, a, _), (hm, r0, d, v), (_, rs, ss, _) = f1.arms
    v = unit(v + frame(v).T @ t1["x"][4:6])
    for da, dd in [
        (0.0, 0.0),
        (-0.25 * d, 0.0),
        (0.25 * d, 0.0),
        (0.0, 0.25 * d),
        (0.0, -0.25 * d),
    ]:
        l = a + da
        D = d + dd
        if (
            not 3.0 < l < limit - 0.25
            or rin - l < margin(m)
            or np.max((PORT + l * u + D * v) @ N.T - H) > -0.1
        ):
            continue
        upper = ceiling(kinetic(rin - l, m), u @ v, m, hm, 16.0 * P)
        ri = min(r0 - da, radiant(upper, hm))
        if ri - D < margin(hm):
            continue
        maximum = ceiling(kinetic(ri - D, hm), v @ z, hm, o, 16.0 * P)
        rf = min(rs - dd - da, radiant(maximum, o))
        ell = min(ss - dd - da, rf, towall_cm(PORT + l * u + D * v, z)[0])
        if ell < 3.0 or rf < margin(o) + 4.0:
            continue
        test(((m, rin, l, u), (hm, ri, D, v), (o, rf, ell, z)), seed, phase)
    top, F3, S, seed, phase = max(trials, key=lambda a: a[0])
    turns = F3.turns(S)
    if not turns:
        return
    c0, c1 = turns
    scores = (y * np.log(S["v"] / t["v"]) - S["v"] + t["v"]) / DSP
    modules = np.zeros(len(y), int)
    valid = np.flatnonzero(rev >= 0)
    modules[rev[valid]] = valid // 100
    blocks = np.bincount(modules, weights=scores)
    gain = top - null
    held = gain - blocks.max()

    # Auxiliary time test, common trigger offset, maximum 2 PE weight.
    def residual(G, T):
        pts = G.split(T["x"][:-3])[0]
        tm = G.flight[G.i] + np.linalg.norm(G.p[G.j] - pts[G.i], axis=1) * (1.388 / 29.9792458)
        V = G.bin(T["mu"])
        mu = G.bin(T["mu"] * tm) / np.maximum(1.0e-12, V)
        return obs - mu[ix], (V / T["v"])[ix]

    a1, s1 = residual(f, t)
    a2, s2 = residual(F3, S)
    wt = np.minimum(s1, s2) * np.minimum(2.0, q)

    def timecost(x):
        u = np.argsort(x)
        off = x[u[np.searchsorted(wt[u].cumsum(), 0.5 * wt.sum())]]
        return wt @ np.minimum(9.0, (x - off) ** 2) / 2.0

    Y = F3.visible(S)
    X0 = f.visible(t)
    delta = (Y / S["v"])[..., ix]
    old = (X0 / t["v"])[..., ix]
    assert np.isfinite(delta).all() and delta.min() >= 0.0 and delta.sum(0).max() <= 1.0 + 1.0e-7
    (_, _, A, _), (mid, rr, B, _), (_, R, C, _) = F3.arms
    info = dict(
        b=b,
        j=j,
        seed=seed,
        sp=r["sp"],
        angle=r["angle"],
        L=L,
        base=f.arms[0][2],
        first=A,
        length=B,
        last=C,
        species="proton" if mid == P else "pion",
        loss=phase,
        ki=kinetic(rin - A, m),
        km=kinetic(rr, mid),
        ko=kinetic(R, o),
        angle1=c0["angle_deg"],
        angle2=c1["angle_deg"],
        sep1=c0["score"],
        sep2=c1["score"],
        wall1=c0["L_out_cm"],
        wall2=c1["L_out_cm"],
        raw=scores.sum(),
        gain=gain,
        held=held,
        clock=timecost(a1) - timecost(a2),
        gain2=gain - np.sort(blocks)[-2:].sum(),
        shift=np.linalg.norm(S["x"][4:6]),
        amp=S["w"][-3],
        pedestal=S["w"][-2],
        spill=S["w"][-1],
        n=len(trials),
        search=len(coarse),
    )
    return info, np.vstack((delta, old)).T


def measure(Z, beam, times, F, b, r):
    if not b or not r or F.shape[1] != 3:
        return
    h = prongs(Z, beam)
    g = Z["groups"]
    assert h and h["tag"] == r["tag"]
    U = g["fractions"]
    j = 3 - b
    if not np.array_equal(F[:, j], U[:, h["j"]]):
        return
    w = np.minimum(2.0, g["charges"])
    A = U[:, h["b"]]
    agreement = 2.0 * (w @ np.minimum(A, F[:, b])) / max(1.0e-8, w @ (A + F[:, b]))
    if agreement < 0.95:
        return
    return field_fit(h, r, beam, g, F, b, j, times)
