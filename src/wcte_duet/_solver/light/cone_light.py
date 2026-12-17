"""Conditional Cherenkov reconstruction at an interruption of the incident track.

The unassigned charge and all quiet tubes enter a common optical likelihood.
The beam travels down +z. Units are cm, radians, MeV and ns.
"""

import math
import numpy as np
from numba import njit
from functools import lru_cache
from ..beam_material import stopping, scattering_power

C = 29.9792458
N = 1.344
NG = 1.388
PION = 139.57039
GAIN = 1.0527089682369137
YIELD = 83139.16275188784 / 10.0 / (2.0 * math.pi) ** 1.5


@lru_cache(maxsize=2)
def medium(mass=PION):
    """Tabulate continuous slowing and angular diffusion down to threshold."""
    threshold = mass * (1.0 / np.sqrt(1.0 - N**-2) - 1.0)
    k = np.geomspace(threshold, 2400.0, 4097)
    mid = (k[1:] + k[:-1]) / 2
    ds = np.diff(k) / stopping(mid, mass)
    s = np.r_[0.0, np.cumsum(ds) * 0.1]
    var = np.r_[0.0, np.cumsum(ds * scattering_power(mid, mass))]
    theta = np.arccos(np.clip(1.0 / (N * np.sqrt(1.0 - (mass / (k + mass)) ** 2)), 0.0, 1.0))
    return s, var, theta


@njit(cache=True)
def interp(z, grid, values):
    if z <= grid[0]:
        return values[0]
    j = np.searchsorted(grid, z)
    if j >= len(grid):
        return values[-1]
    f = (z - grid[j - 1]) / (grid[j] - grid[j - 1])
    return values[j - 1] + f * (values[j] - values[j - 1])


@njit(cache=True)
def trace(X, D, depth, u, theta, length, medium, em, cutoff=0.0):
    # Trace deposition along a finite path. The electron alternative has a
    # broad cone at saturation and can begin away from the inferred vertex.
    s, v, t = medium
    if em:
        travel = length
        start = theta
    else:
        ran = interp(theta, t, s)
        travel = max(0.5, ran * length)
        start = 0.0
        spread = interp(ran, s, v)
    n = max(6, min(36, int(math.ceil(travel / 2.0))))
    ds = travel / n
    # Limit the quadrature to the instrumented water vessel.
    out = np.zeros(len(X))
    for j in range(n):
        a = start + (j + 0.5) * ds
        x = a * u[0]
        y = a * u[1]
        z = a * u[2] + depth
        if x * x + (z - 134.8763) ** 2 > 157.0**2 or abs(y - 42.47625) > 136.0:
            break
        if em:
            op = math.acos(1.0 / N)
            var = 0.11**2 + 0.16**2 * (a - start) / 36.0
        else:
            rem = ran - a
            op = interp(rem, s, t)
            var = max(0.0, spread - interp(rem, s, v))
        if not em and cutoff > 0.0:
            # Integrate even a partial slice when the threshold falls inside it.
            visible = min(1.0, max(0.0, (rem - cutoff) / ds + 0.5))
            if visible == 0.0:
                break
        else:
            visible = 1.0
        const = YIELD * visible * math.sin(op) * ds
        for i in range(len(X)):
            rx = X[i, 0] - x
            ry = X[i, 1] - y
            rz = X[i, 2] - z
            along = rx * u[0] + ry * u[1] + rz * u[2]
            if along <= 0.0:
                continue
            d2 = rx * rx + ry * ry + rz * rz
            if along * along < 0.18 * d2:
                continue
            d = math.sqrt(d2)
            inc = -(D[i, 0] * rx + D[i, 1] * ry + D[i, 2] * rz) / d
            if inc <= -0.55:
                continue
            eff = max(inc, 0.0) + 0.16 * max(0.0, 1.0 - abs(inc)) ** 2
            ratio = a * along / d2
            variance = 0.020**2 + 7.71 / d2 + var * (1.0 + ratio + ratio * ratio / 3.0)
            # Bound the tails before doing expensive angular quadrature.
            angle = math.acos(min(1.0, along / d)) - op
            if angle * angle < 25.0 * variance:
                out[i] += (
                    const
                    * eff
                    * math.exp(-0.5 * angle * angle / variance)
                    / ((d2 + 100.0) * math.sqrt(variance))
                )
    return out


@njit(cache=True)
def evaluate(X, D, depth, u, theta, length, medium, em, obs, noise, clock, slope, time):
    field = trace(X, D, depth, u, theta, length, medium, em)
    norm = field.sum()
    if norm < 1.0:
        return -1.0e6, 0.0, field, field, 0.0, 0.0, 0.0
    h = 0.0
    ratio = np.zeros(len(X))
    for i in range(len(X)):
        if obs[i] <= 0 or field[i] < 1.0e-6:
            continue
        rx = X[i, 0]
        ry = X[i, 1]
        rz = X[i, 2] - depth
        d = math.sqrt(rx * rx + ry * ry + rz * rz)
        t0 = clock + depth * slope + NG * d / C
        dt = time[i] - t0
        # A prompt pulse is more likely than a uniform accidental within
        # the readout. Keep the boost modest since backgrounds also share
        # the interaction clock.
        ratio[i] = field[i] / noise[i] * 1.55 * math.exp(-0.5 * (dt / 1.55) ** 2)
    scale = 1.0
    for _ in range(4):
        h = 0.0
        for i in range(len(X)):
            if ratio[i] > 0:
                p = ratio[i] * scale
                h += obs[i] * p / (1.0 + p)
        scale = min(2.0, max(0.20, h / norm))
    gain = 0.0
    dev = 0.0
    support = 0.0
    for i in range(len(X)):
        mu = field[i] * scale
        gain -= mu
        if ratio[i] > 0.0:
            gain += math.log1p(ratio[i] * scale) * obs[i]
        f = ratio[i] * scale / (1.0 + ratio[i] * scale)
        ratio[i] = f
        assigned = obs[i] * f
        support += assigned
        dev += (math.sqrt(assigned) - math.sqrt(mu)) ** 2
    # Prevent a tiny fragment of an overly bright hypothesis winning the search.
    loss = 0.5 * (math.log(scale) / 0.26) ** 2
    return gain / 1.2 - loss, scale, ratio, field, dev, norm, support


@njit(cache=True)
def refine(X, D, medium, L, axis, opening, em, obs, noise, t0, slope, time):
    u = axis.copy()
    side = np.array([-u[1], u[0], 0.0])
    side /= max(1.0e-8, math.sqrt(side @ side))
    up = np.cross(u, side)
    if em:
        config = np.array([0.0, 0.0, 0.0, 0.0, 26.0])
        scale = np.array([0.14, 0.14, 9.0, 14.0, 16.0])
    else:
        config = np.array([0.0, 0.0, 0.0, opening, 1.0])
        scale = np.array([0.10, 0.10, 8.0, 0.06, 0.40])
    best = -1.0e10
    bestx = config.copy()
    # Compete alternative path lengths and directions. Changes are accepted
    # only on the same all-channel likelihood.
    for j in range(5):
        for k in (3, 0, 1, 2, 4):
            base = bestx.copy()
            for sign in (0.0, -1.0, 1.0):
                if sign == 0.0 and best > -1.0e9:
                    continue
                c = base.copy()
                c[k] += sign * scale[k]
                if abs(c[2]) > 22.0 or L + c[2] <= 0 or L + c[2] > 289:
                    continue
                if em:
                    if c[3] < 0.0 or c[3] > 90.0 or c[4] < 3.0 or c[4] > 80.0:
                        continue
                else:
                    if c[4] < 0.10 or c[4] > 1.0 or c[3] < 0.215 or c[3] > 0.715:
                        continue
                a = u + c[0] * side + c[1] * up
                a /= math.sqrt(a @ a)
                s = evaluate(
                    X, D, L + c[2], a, c[3], c[4], medium, em, obs, noise, t0, slope, time
                )[0]
                val = s - 0.5 * (c[2] / 10.0) ** 2
                if val > best:
                    best = val
                    bestx = c
        scale *= 0.64
    c = bestx
    a = u + c[0] * side + c[1] * up
    a /= math.sqrt(a @ a)
    sample = evaluate(X, D, L + c[2], a, c[3], c[4], medium, em, obs, noise, t0, slope, time)
    return best, c, a, sample


@njit(cache=True)
def ambient(x, y):
    # Leave each tube out. Model the broader light field around it, using
    # the measured charges and the dark area in a 40 cm neighbourhood.
    r = np.zeros(len(x))
    mean = 0.08 * y.sum() / len(y)
    active = np.flatnonzero(y > 0.0)
    for i in range(len(x)):
        total = 0.0
        for j in active:
            if i == j:
                continue
            d2 = (x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2 + (x[i, 2] - x[j, 2]) ** 2
            if d2 < 14400.0:
                total += min(12.0, y[j]) * math.exp(-d2 / 3200.0)
        r[i] = 0.018 + mean + total / 115.0
    return r


def cut_range(mass, water):
    energy = mass / np.sqrt(1.0 - N**-2) + 30.0
    angle = np.arccos(1.0 / (N * np.sqrt(1.0 - (mass / energy) ** 2)))
    return np.interp(angle, water[2], water[0])


def check(pos, norm, rev, ids, q, t, unassigned, t0, slope, cand):
    """Fit both charged-mass hypotheses and a displaced electromagnetic source.

    All luminous steps affect the measured signal. A second integration
    keeps only the portion above the 30 MeV analysis margin. Its relative
    intensity at each receiver bounds the charge reported as eligible.
    """
    ix = rev[ids]
    obs = np.bincount(ix, weights=q * unassigned / GAIN, minlength=len(pos))
    clock = np.zeros(len(obs))
    clock[ix] = t
    noise = ambient(pos, obs)
    u = np.array([cand["x"], cand["y"], cand["mu"]])
    L = cand["depth"]

    def solve(mass, angle, em=False):
        return refine(pos, norm, medium(mass), L, u, angle, em, obs, noise, t0, slope, clock)

    h = solve(PION, np.radians(cand["opening"]))
    # A solution pinned near the visibility boundary deserves a second,
    # unconstrained, low-energy start.
    if h[1][3] < 0.51:
        h = max(h, solve(PION, 0.33), key=lambda z: z[0])
    p = solve(938.27208816, 0.31)
    a = p[0] - h[0]
    mass = 938.27208816 if a > 0 else PION
    score, c, axis, (_, gain, frac, field, dev, total, amount) = p if a > 0 else h
    e = solve(PION, 0.725, True)[0]
    w = medium(mass)
    threshold = cut_range(mass, w)
    margin = mass * (
        1.0 / np.sqrt(1.0 - (1.0 / (N * np.cos(c[3]))) ** 2) - 1.0 / np.sqrt(1.0 - 1.0 / N**2)
    )
    before = trace(pos, norm, L + c[2], axis, c[3], c[4], w, False, threshold)
    ratio = np.clip(before / np.maximum(field, 1.0e-10), 0.0, 1.0)
    whole = unassigned * frac[ix]
    y = whole * ratio[ix]
    wt = whole * q.clip(max=2.0)
    direct = wt.sum()
    after = unassigned - whole
    charge = field * gain
    share = charge / (charge.sum() + 1.0e-12)
    cost = np.linalg.norm(np.sqrt(share) - np.sqrt(frac * obs / max(amount, 1.0e-10))) ** 2
    moment = pos[ix] - [0.0, 0.0, L + c[2]]
    dt = t - t0 - (L + c[2]) * slope - NG * np.linalg.norm(moment, axis=1) / C
    return dict(
        ch=score,
        diff=score - e,
        proton=a,
        margin=margin,
        root=cost,
        scale=gain,
        turn=np.degrees(np.arccos(np.clip(axis[2], -1.0, 1.0))),
        left=np.maximum(q * after - 2.0, 0.0).sum(),
        jitter=np.sqrt(dt**2 @ wt / max(direct, 1.0e-8)),
        dt=dt @ wt / max(direct, 1.0e-8),
        tail=direct - np.bincount(ids // 100, weights=wt).max(),
        model_occ=-np.expm1(-before * gain).sum(),
    ), y
