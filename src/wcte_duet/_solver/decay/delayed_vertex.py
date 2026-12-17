"""Test for light emitted near or beyond the endpoint of a slowing proton.
Only measured pulses and independently fitted full-path parameters are used.
The proton's kinetic energy, end of Cherenkov emission, residual material
range and flight time are inferred. No event ID or true beam momentum enters.
Units ns, cm, MeV. These scores are approximate model comparisons.
"""

import numpy as np
from scipy.special import ndtr
from functools import lru_cache
from ..beam.beam_kink import water
from ..beam_material import stopping
from ..ring_geometry import N, H
from ..views.radiance_view import cap, PORT
from ..light.causal_returns import surfaces, gauss, DT
from ..beam.unbroken import DSP

PROTON = 938.27208816
C = 29.9792458
G = 1.388 / C


@lru_cache(1)
def transport():
    low = PROTON * (1.0 / np.sqrt(1.0 - 1.0 / 1.344**2) - 1.0)
    e = np.unique(np.r_[np.geomspace(1.0, low, 4097), np.geomspace(low, 3000.0, 4097)])
    mid = (e[1:] + e[:-1]) * 0.5
    beta = np.sqrt(1.0 - (PROTON / (mid + PROTON)) ** 2)
    dx = 0.1 * np.diff(e) / stopping(mid, PROTON)
    sr = np.r_[0.0, np.cumsum(dx)]
    dt = np.r_[0.0, np.cumsum(dx / (beta * C))]
    h = int(np.searchsorted(e, low))
    return sr - sr[h], dt - dt[h], e


def trajectory(full):
    R, time, E = transport()
    last = np.asarray(full["xyz"])
    tang = np.asarray(full["tangent"])
    start = np.r_[full["pos"], 0.0] + PORT
    chord = last - start
    L = full["length"]
    rng = full["rg"]
    exit = bool(L < rng - 0.01)
    # The material transport after optical threshold is hypothetical.
    # Any observed terminal light competes against the ordinary beam null.
    rem = max(0.0, rng - L)
    stop = -R[0]
    head = np.linspace(-L, 0.0, max(4, int(L / 8.0) + 2))
    below = np.linspace(0.0, stop, 19)
    if exit:
        below = below[:1]
    s = np.r_[head, below[1:]]
    pos = (
        last
        + np.minimum(0.0, s[:, None]) * chord / max(0.01, L)
        + np.maximum(0.0, s[:, None]) * tang
    )
    inside = (pos @ N.T <= H + 0.01).all(1)
    # Disallow extrapolating through the wall if the fitted end itself
    # already lies outside the instrument.
    if not inside[len(head) - 1]:
        inside[len(head) :] = False
    t0 = float(np.interp(rng, R, time))
    t = t0 - np.interp(rem - s, R, time)
    return pos[inside] - PORT, t[inside], s[inside], exit


def median(a, w):
    j = a.argsort()
    return a[j[min(len(j) - 1, np.searchsorted(w[j].cumsum(), 0.5 * w.sum()))]]


def waves(centers, tof, p, n, ix, t, sig, lo, hi, blur):
    r = p[None] - centers[:, None, :]
    r2 = np.maximum(1.0, np.einsum("ijk,ijk->ij", r, r))
    d = np.sqrt(r2)
    a = cap(-np.einsum("ijk,jk->ij", r, n) / d) / (r2 + 100.0)
    arrival = tof[:, None] + G * d
    # Softening approximates a distribution of conversion vertices and
    # PMT timing. Normalize the gate on all PMTs including the quiet ones.
    scale = np.hypot(sig, blur)
    s0 = float(np.median(scale))
    eff = ndtr((hi - arrival) / s0) - ndtr((lo - arrival) / s0)
    total = np.maximum(1.0e-12, (eff * a).sum(1))
    J = a[:, ix] * gauss(t[None, :] - arrival[:, ix], scale) / total[:, None]
    return J, arrival[:, ix]


def intensity(cols, Y, steps=32):
    # Conditional on the total residual charge. Every column is a density
    # normalized on the quiet and illuminated receivers within the gate.
    w = np.full(cols.shape[0], 1.0 / cols.shape[0])
    for _ in range(steps):
        w = w * (cols @ (Y / np.maximum(1.0e-30, w @ cols)))
        w += 0.5
        w /= w.sum()
    rate = w @ cols
    return w, rate


def improve(B, alt, Y):
    # Profile the total excess and a common fitted background. Refit the
    # individual background fractions afterwards for the preferred location.
    r = alt / B
    q = np.full(len(alt), 0.2)
    for _ in range(20):
        y = q[:, None] * r
        q = (y / (1.0 - q[:, None] + y) @ Y + 0.5) / (Y.sum() + 1.0)
    v = 1.0 + q[:, None] * (r - 1.0)
    return np.log(v) @ Y / DSP


def reflection(ix, t, sig, w, low, high):
    # Mirror and diffuse delay distributions computed from the measured
    # earliest pulses. Exclude all channels on the same module at source.
    delay, kernels = surfaces()
    a = np.flatnonzero(w > 1.0e-6)

    W = w[a]
    lag = t - t[a, None] - delay[ix[a, None], ix[None, :]]
    spread = np.sqrt(sig[None, :] ** 2 + sig[a, None] ** 2 + (15.0 * G) ** 2)
    dt = gauss(lag, spread)
    width = np.sqrt(sig[a] ** 2 + np.median(sig) ** 2 + (15.0 * G) ** 2)[:, None]
    mats = []
    for K, H0 in kernels[:2]:
        vals = (W[:, None] * K[ix[a, None], ix[None, :]] * dt).sum(0)
        lag = t[a, None] + DT * np.arange(H0.shape[1])[None, :]
        norm = W @ ((H0[ix[a]] * (ndtr((high - lag) / width) - ndtr((low - lag) / width))).sum(1))
        mats.append(vals / max(1.0e-12, norm))
    return mats


def test(g, b, times, record, X):
    q = g["charges"]
    ids = g["pmt_ids"]
    t = np.asarray(times)[g["input_indices"]].astype(float)
    if not b or not len(q):
        return
    B = g["fractions"][:, b]
    S, A, U, V, t1, t2 = X.T
    w = np.minimum(2.0, q)
    weight = w * B * S / A * (t1 > 0.0)
    if weight.sum() < 15.0:
        return
    p, n, rev, *_ = water("proton")
    ix = rev[ids]
    shift = median(t - t1, weight)
    t -= shift
    sig = np.sqrt(1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355
    mid = 0.5 * (t.min() + t.max())
    span = max(15.0, np.ptp(t))
    lo = mid - 0.5 * span
    hi = mid + 0.5 * span
    xyz, tof, s, exit = trajectory(record["full"])
    if len(s) < 3 or (s < -1.0).sum() < 2:
        return
    direct, clock = waves(xyz, tof, p, n, ix, t, sig, lo, hi, 0.55)
    diffuse, _ = waves(xyz, tof, p, n, ix, t, sig, lo, hi, 1.6)
    # Compare isotropic light from along the measured beam with a source
    # seen after radiation stops, both phased to the same fitted proton.
    side = s < -1.0
    refl = reflection(ix, t, sig, weight, lo, hi)
    uniform = np.full(len(t), 1.0 / (span * len(p)))
    halo = direct[side].mean(0)
    null = np.vstack([uniform, *refl, halo, diffuse[side].mean(0)])
    # Include a possible interaction in the final ~11 cm above threshold.
    edge = s >= -12.0
    if not edge.any():
        return
    M = np.vstack([direct[edge], diffuse[edge]])
    ds = np.tile(s[edge], 2)
    G = np.divide(S, A)
    soft = (1.0 - G) * (1.0 - B)
    old = 1.0 - B
    notes = {}
    columns = []
    # We also retain an independent, more inclusive unbroken-beam residual.
    for key, y in [("unclaimed", w * soft), ("outside", w * old), ("independent", w * (1.0 - G))]:
        if y.sum() < 5.0:
            continue
        par, base = intensity(null, y)
        v = improve(base, M, y)
        a = int(np.argmax(v))
        model = M[a]
        mix, aug = intensity(np.vstack([null, model]), y)
        ratio = np.maximum(0.0, mix[-1] * model / aug)
        gain = y * np.log(aug / base) / DSP
        module = np.bincount(ids // 100, weights=gain)
        pulse = y * ratio
        occupancy = np.bincount(ix, weights=pulse, minlength=len(p))
        residual = t - clock[edge][a % int(edge.sum())]
        sites = np.minimum(1.0, occupancy).sum()

        # Alternative delayed source versus the bright charged beam. Reject
        # a branch that is effectively a uniform shift of the clock.
        def score_cols(Y, cols):
            _, d = intensity(cols, Y)
            _, x = intensity(np.vstack([cols, model]), Y)
            return float(Y @ np.log(x / d) / DSP)

        added = score_cols(y, np.vstack([null, direct[side][-1]]))
        decoupled = score_cols(y, np.vstack([null, M.mean(0)]))
        capcut = np.bincount(ids // 100, weights=pulse)
        notes[key] = dict(
            delta=float(gain.sum()),
            scan=float(np.log(len(M))),
            outside=float(gain.sum() - module.max()),
            child=float(pulse.sum()),
            residue=float(y.sum()),
            sites=float(sites),
            distance=float(ds[a]),
            broad=bool(a >= edge.sum()),
            fraction=float(mix[-1]),
            pre=par.tolist(),
            post=mix.tolist(),
            support=float(median(residual, pulse)),
            fixed=v[a],
            advanced=added,
            local=decoupled,
            modules=int((capcut >= 1.0).sum()),
            dominance=float(capcut.max() / max(0.01, pulse.sum())),
            exposure=float((pulse * G).sum() / max(0.01, pulse.sum())),
        )
        columns.append(ratio)
    if not notes:
        return
    z = record["full"]
    return dict(
        methods=list(notes),
        tests=notes,
        offset=float(shift),
        exit=exit,
        stop=float(s[-1]),
        length=z["length"],
        rg=z["rg"],
        observed=record["observed"],
        available=float(w @ soft),
        calibration=z["amp"],
    ), np.column_stack(columns)


def measure(Z, beam, times):
    if beam != "proton" or not Z["beam_column"]:
        return
    from ..beam.unbroken import measure as fit

    r = fit(Z, beam, times)
    if not r:
        return
    return test(Z["groups"], Z["beam_column"], times, *r)
