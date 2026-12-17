"""Use the radiance of an incident charged trajectory to reassess unclaimed pulses."""

import numpy as np
from ..tracks.hinge_path import Path, background, water, GAIN
from ..beam_material import stopping
from ..views.network_view import neighbors
from functools import lru_cache


@lru_cache(2)
def margin(sp):
    """Distance from the 30 MeV margin to threshold in water, in cm."""
    m = 139.57039 if sp == "pion" else 938.27208816
    threshold = m * (1.0 / np.sqrt(1.0 - 1.0 / 1.344**2) - 1.0)
    u = np.linspace(threshold, threshold + 30.0, 513)
    return np.sum(np.diff(u) / stopping(0.5 * (u[1:] + u[:-1]), m)) * 0.1


def measure(sp, ids, q, t, beam, grey, depth, R, clock):
    """Refine the continuous incoming path conditional on assigned light.

    All instrumented tubes contribute to the expected charge. The path
    has a free entry point, direction, slowing rate and Gaussian angular
    deflections. Test nearby endpoints, then retain the best integrated
    optical score including the path priors.
    """
    # Input range ends at the visibility margin, the fitted path uses full range.
    pos, norm, rev, *_ = water(sp)
    ix = rev[ids]
    K = neighbors(sp)

    def pool(f):
        return np.bincount(ix, weights=q * f / GAIN, minlength=len(pos))

    tagged = pool(beam)
    if tagged.sum() < 8.0:
        return
    data = background(sp, tagged, np.zeros_like(tagged))
    stop = margin(sp)
    starts = []
    for dx in (0.0, -5.0, 5.0, 12.0):
        L = max(1.5, depth + dx)
        if L > 289.0:
            continue
        obj = Path(sp, L, max(R, L) + stop)
        fit = obj.fit(data, iterations=10)
        if fit is not None:
            starts.append(fit)
    if not starts:
        return
    a = max(starts, key=lambda v: v["z"]["score"])
    # Do not count late emission below the analysis margin as direct.
    obj = a["obj"]
    h = a["w"][: obj.n]
    r = obj.R - obj.t + obj.D @ h
    below = r < stop
    F = a["light"]
    alive = F[~below]
    A = alive.sum(0)
    if not len(alive) or A.sum() <= 1.0:
        return
    # Per-PMT time of flight, integrated over possible emission points.
    rays = a["rays"][~below]
    ds = obj.ds
    dt = 1.344 * np.cos(rays[:, 6]) * ds / 29.9792458
    tau = np.cumsum(dt) - 0.5 * dt
    distance = np.linalg.norm(rays[:, None, :3] - pos[None, ix, :], axis=2)
    lag = t[None, :] - clock - tau[:, None] - distance * 1.388 / 29.9792458
    timed = (alive[:, ix] * np.exp(-0.5 * (lag / 1.55) ** 2)).sum(0)
    grey_field = pool(grey)
    ambient = 0.02 + 0.08 * grey_field.mean() + 0.4 * (K @ grey_field)
    own = a["mu"] - A
    post = A / np.maximum(1.0e-12, a["mu"])
    w = np.minimum(q, 2.0)
    supported = w @ (beam * post[ix]) / max(0.001, w @ beam)
    expected = A.sum()
    z = a["z"]
    return dict(
        gain=z["score"],
        length=z["length"],
        amp=z["amp"],
        entry=z["entry"],
        direction=z["direction"],
        sky=z["sky"],
        near=z["local"],
        direct=expected,
        predicted=-np.expm1(-A).sum(),
        measured=tagged.sum(),
        owned=tagged @ post,
        core=supported,
    ), np.c_[A[ix], timed, own[ix], ambient[ix]]


def balance(q, beam, grey, field, amplitude):
    """Transfer PE to underfilled PMTs from incompatible overfilled ones.

    Require agreement of the opening angle and pulse time. Compare the
    observed beam light to the nominal calibrated yield. Use the smaller
    of the two available budgets so that the beam charge is invariant.
    """
    signal, timed, residual, ambient = field.T
    direct = timed * 1.55
    noise = np.maximum(0.0, residual) + ambient
    illum = direct / (direct + noise)
    predicted = signal / amplitude
    current = q * beam / GAIN
    delta = np.maximum(0.0, predicted - current)
    take = np.minimum(grey * illum, delta * GAIN / np.maximum(q, 1.0e-6)) * (illum > 0.5)
    give = beam * np.maximum(0.0, 1.0 - predicted / np.maximum(current, 1.0e-8)) * (illum < 0.5)
    need = q @ take
    supply = q @ give
    if min(need, supply) <= 1.0e-10:
        return None
    common = min(need, supply)
    return take * (common / need) - give * (common / supply)


def review_beam(sp, ids, q, t, F, b):
    """Revisit the incoming column without changing any ring counts."""
    from .companion import clock_at_entry

    entry = clock_at_entry(sp, ids, q, t, F, b, include_range=True)
    if entry is None:
        return F
    L, _, t0, R = entry
    pair = measure(sp, ids, q, t, F[:, b], F[:, 0], L, R, t0)
    if pair is None:
        return F
    r, v = pair
    delta = balance(q, F[:, b], F[:, 0], v, r["amp"])
    if delta is None:
        return F
    out = F.copy()
    out[:, 0] -= delta
    out[:, b] += delta
    return out
