"""Check a hadronic secondary against a compact, displaced light source.

A photon may travel before converting. Electrons and positrons scatter
readily, spreading their cone axes. A compact conversion can explain an
apparent second track even if the track cannot supply a visible ring
under the 30 MeV energy margin. This review never changes the optical
partition, interaction flags or incoming light.

All positions are in cm, times in ns and energies in MeV.
"""

import math
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.special import i0e
from .cone_light import ambient, YIELD, GAIN, N, NG, C, PION, medium, refine

PROTON = 938.27208816
RADIATION_LENGTH = 36.08
CONVERSION_LENGTH = RADIATION_LENGTH * 9.0 / 7.0
EVIDENCE = np.log(19.0)
CONCENTRATIONS = (0.001, 1.0, 3.0, 8.0, 20.0, 50.0, 100.0)


# angular kernel averaged over a Cherenkov cone for an axially symmetric
# distribution of electron directions exp(kappa*axis.dot(direction)).
@lru_cache(1)
def table():
    """Intensity per cm averaged over random electron directions.

    For an axial von Mises-Fisher distribution, the azimuthal integral
    around the cone reduces to the modified Bessel function I0. We store
    the result on a uniform cosine grid for interpolation in profile().
    """
    z = np.linspace(-1.0, 1.0, 4097)
    k = np.array(CONCENTRATIONS)[:, None]
    argument = k * np.sqrt((1.0 - z * z) * (1.0 - N**-2))
    density = k / (4 * np.pi * np.sinh(k)) * np.exp(k * z / N + argument) * i0e(argument)
    assert np.all(abs((density[:, 1:] + density[:, :-1]).mean(1) * (2 * np.pi) - 1.0) < 0.001)
    return density * YIELD * (2.0 * np.pi) ** 1.5 * (1.0 - N**-2)


@njit(cache=True)
def profile(X, D, O, noise, time, clock, slope, origin, ray, u, a, table):
    # Conditional angular density per sr. Include dark receivers in the
    # exposure. The linear amplitude is the effective emitting length in cm.
    x = a * ray[0]
    y = a * ray[1]
    z = origin + a * ray[2]
    if x * x + (z - 134.8763) ** 2 > 157.0**2 or abs(y - 42.47625) > 136.0:
        return -1.0e12, -1
    nl = len(table)
    norm = np.zeros(nl)
    idx = np.empty(len(X), np.int64)
    r = np.empty((len(X), nl))
    nn = 0
    for i in range(len(X)):
        A = X[i, 0] - x
        B = X[i, 1] - y
        E = X[i, 2] - z
        d = math.sqrt(A * A + B * B + E * E + 1.0e-12)
        inc = -(A * D[i, 0] + B * D[i, 1] + E * D[i, 2]) / d
        if inc <= -0.55:
            continue
        w = (max(inc, 0.0) + 0.16 * max(0.0, 1.0 - abs(inc)) ** 2) / (d * d + 100.0)
        s = max(0.0, min(4095.9999, 2048.0 * (1.0 + (A * u[0] + B * u[1] + E * u[2]) / d)))
        h = int(s)
        l = s - h
        boost = 0.0
        if O[i] > 0:
            dt = time[i] - clock - origin * slope - (a + NG * d) / C
            boost = 1.55 * math.exp(-0.5 * (dt / 1.55) ** 2) / noise[i]
            idx[nn] = i
        for j in range(nl):
            field = w * ((1.0 - l) * table[j, h] + l * table[j, h + 1])
            norm[j] += field
            if boost > 0:
                r[nn, j] = field * boost
        if boost > 0:
            nn += 1
    best = -1.0e12
    index = -1
    for j in range(nl):
        if norm[j] < 0.1:
            continue
        length = 12.0
        for _ in range(6):
            use = 0.0
            for i in range(nn):
                p = r[i, j] * length
                use += O[idx[i]] * p / (1.0 + p)
            length = max(0.02, min(72.0, use / norm[j]))
        # A soft electron with less than 30 MeV cannot radiate more
        # light than a charged particle converting all its energy to
        # ionization at saturation. Allow also a converting photon pair.
        length = min(15.0, length)
        value = -length * norm[j]
        for i in range(nn):
            value += O[idx[i]] * math.log1p(length * r[i, j])
        if value > best:
            best = value
            index = j
    return best / 1.2, index


def unit(v):
    return v / max(np.linalg.norm(v), 1.0e-10)


def direction(rays, w):
    """Return a plane axis and centroid as independent search seeds."""
    # A circular cone through the vertex maps to a plane on the unit sphere.
    centroid = unit(w @ rays)
    M = rays - (w @ rays) / w.sum()
    val, U = np.linalg.eigh((M.T * w) @ M / w.sum())
    axis = U[:, 0]
    if axis @ centroid < 0:
        axis = -axis
    if axis @ centroid < 0.8 or val[0] > 0.40 * val[1]:
        axis = centroid

    def opening(u):
        a = np.arccos(np.clip(rays @ u, -1.0, 1.0))
        j = np.argsort(a)
        op = a[j[np.searchsorted(np.cumsum(w[j]), 0.5 * w.sum())]]
        return np.clip(op, 0.24, 0.708)

    return axis, centroid, opening(axis), opening(centroid)


def diffuse(pos, norm, obs, noise, time, clock, slope, depth, axis, centroid):
    """Fit a compact conversion separated from the interaction point.

    Start on the inferred cone axis, near the light centroid and between
    them. The incident photon and the emitting electron are free to turn
    relative to one another. Include the photon flight time to conversion.
    """
    seeds = [unit(axis), centroid, unit(0.5 * axis + 0.5 * centroid)]

    def test(photon, electron, distance, origin):
        score, index = profile(
            pos, norm, obs, noise, time, clock, slope, origin, photon, electron, distance, table()
        )
        return score, index, distance, origin, photon, electron

    grid = [
        test(p, p, a, depth)
        for p in seeds
        for a in (0.0, 6.0, 15.0, 30.0, 50.0, 80.0, 115.0, 155.0, 205.0)
    ]

    def transverse(u):
        x = unit(np.cross(u, np.eye(3)[np.argmin(abs(u))]))
        return x, np.cross(u, x)

    fit = max(grid, key=lambda r: r[0])
    for step in (1.0, 0.5, 0.25, 0.125):
        _, _, a, z, p, u = fit
        shifts = [(10 * step, 0.0), (-10 * step, 0.0), (0.0, 10 * step), (0.0, -10 * step)]
        options = [test(p, u, max(a + da, 0.0), z + dz) for da, dz in shifts]
        for d in transverse(u):
            for sign in (-0.24, 0.24):
                options.append(test(p, unit(u + d * step * sign), a, z))
        if a > 0.0:
            for d in transverse(p):
                for sign in (-0.16, 0.16):
                    options.append(test(unit(p + d * step * sign), u, a, z))
        fit = max([fit] + options, key=lambda r: r[0])
    return fit[:3]


def fit_charged(X, D, rev, ids, q, t, f, t0, m, L):
    """Fit a slowing pion and proton starting near the incident endpoint."""
    ix = rev[ids]
    y = np.bincount(ix, weights=q * f / GAIN, minlength=len(X))
    clock = np.zeros(len(y))
    clock[ix] = t
    noise = ambient(X, y)
    r = X[ix] - [0.0, 0.0, L]
    d = np.maximum(0.1, np.linalg.norm(r, axis=1))
    dt = t - t0 - m * L - NG * d / C
    w = np.minimum(q, 2.0) * f
    wt = w * np.exp(-0.5 * (dt / 2.2) ** 2)
    if wt.sum() < 0.01:
        wt = w
    axis, centroid, op, ang = direction(r / d[:, None], wt)

    def charged(mass):
        grid = [(axis, op)]
        if axis @ centroid < 0.999:
            grid.append((centroid, ang))
        grid.append((axis, 0.31 if op > 0.45 else 0.59))
        models = [
            refine(X, D, medium(mass), L, u, theta, False, y, noise, t0, m, clock)
            for u, theta in grid
        ]
        return max(models, key=lambda v: v[0])

    pion = charged(PION)
    best = max((pion, charged(PROTON)), key=lambda v: v[0])
    mass = PION if best is pion else PROTON
    return best, mass, ix, y, noise, clock, r, axis


def compare(X, D, rev, ids, q, t, f, t0, m, L):
    """Refit a single secondary as a pion, proton and compact conversion.

    Assigned fractions are treated as conditional observations. This
    approximate score is not a calibrated probability of particle type.
    """
    best, _, ix, y, noise, clock, r, axis = fit_charged(X, D, rev, ids, q, t, f, t0, m, L)
    depth = L + best[1][2]
    # Start the photon at the common beam endpoint, not at the depth
    # optimized under the competing charged-particle hypothesis. Recompute
    # the broad light centroid without the prompt-time cut. A displaced
    # conversion need not follow the beam vertex clock.
    light = (np.minimum(q, 4.0) * f) @ (r / np.maximum(np.linalg.norm(r, axis=1)[:, None], 1.0e-12))
    photon = unit(light) if np.linalg.norm(light) >= 1.0e-5 else unit(axis)
    score, index, distance = diffuse(X, D, y, noise, clock, t0, m, L, axis, photon)
    if index < 0:
        return None
    delay = t - t0 - m * depth - NG * np.linalg.norm(X[ix] - [0.0, 0.0, depth], axis=1) / C
    direct = np.maximum(q * f - 2.0, 0.0) @ np.exp(-0.5 * (delay / 1.7) ** 2)
    return best[0], score, distance, CONCENTRATIONS[index], direct


def supports_conversion(charged, soft, distance, kappa):
    """Require an interior broad-cone solution and a displaced source.

    A fit at the narrowest tested angular width provides no evidence of
    diffusion. Penalize long photon flights with exponential survival.
    The evidence cut is conservative because many positions were tested.
    """
    corrected = soft - distance / CONVERSION_LENGTH
    return (
        distance >= RADIATION_LENGTH
        and kappa < CONCENTRATIONS[-1]
        and corrected > 6 * EVIDENCE
        and corrected - charged > EVIDENCE
    )


def candidate(pos, norm, rev, ids, q, t, F, b, M, t0, slope, L):
    """Select at most one secondary from an event with diffuse excess light."""
    diffuse_pe = np.maximum(q * M[:, 0] - 2.0, 0.0).sum()
    if diffuse_pe <= 0.0:
        return None
    best = None
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        f = F[:, j]
        if np.minimum(q, 2.0) @ f < 5.0:
            continue
        result = compare(pos, norm, rev, ids, q, t, f, t0, slope, L)
        if result is None or not supports_conversion(*result[:4]):
            continue
        charged, soft, distance, _, direct = result
        # Require more high-charge light outside the mixed explanation
        # than in the suspect arm. This guards isolated bright secondaries.
        if diffuse_pe <= direct:
            continue
        score = soft - charged - distance / CONVERSION_LENGTH
        if best is None or score > best[0]:
            best = (score, j)
    return best[1] if best is not None else None
