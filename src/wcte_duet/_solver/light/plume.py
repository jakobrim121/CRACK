"""Fit displaced EM light on non-beam columns of the full readout.
A saturated core has two edges set by conversion depth and path length.
The remainder competes with softer photons, scattered light and the
other candidate cores. All positions in cm, coordinates measured from
the beam entrance, times in ns, charge in PE.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks.parallax_track import (
    seeds,
    photon,
    electron,
    rays,
    water,
    PORT,
    GAIN,
    neighbors,
    SAT,
    H,
    N,
    X0,
    incoming,
    contrast,
    module,
)
from .fusion import residual
from .photon_residue import fields


def solve(R, U, x, y, seed, base, K, mod):
    fit = photon(R, U, seed, y, base)
    if not fit:
        return
    ell, u, d, L, g, amp, r = fit
    if L < 1.0 or r.sum() < 5.0:
        return
    # The direct track scatters continuously. Widen the narrowest
    # component at fixed brightness in a separate robustness test.
    wide = electron(R, u, d, L, max(0.65, g))[0][0]
    halo = fields(x, R[5], R[4], u[None, :], np.array([d]), 80.0)[1][0]
    core = r
    wide *= core.sum() / max(0.001, wide.sum())
    halo *= core.sum() / max(0.001, halo.sum())

    def norm(z):
        return z / max(z.sum(), 0.001)

    rate = core + base
    gain, held, pull = contrast(y * np.log(rate / base) + base - rate, y, mod)
    # Conditional coverage using capped seed weights limits attraction
    # to a bright nearby cone which happened to touch this patch.
    cover = seed @ (core / rate) / seed.sum()
    local = norm(0.6 * seed + 0.4 * (K @ seed))
    agree = 1.0 - 0.5 * np.abs(norm(core) - local).sum()
    info = dict(
        axis=u.tolist(),
        d=d,
        length=L,
        scatter=g,
        amp=amp,
        score=ell,
        core=core.sum(),
        kinetic=2.0 * X0 * np.expm1(L / X0),
        cov=cover,
        agree=agree,
        gain=gain,
        held=held,
        pull=pull,
    )
    return info, core, wide, halo


def measure(Z, beam, times, F, b, I, t):
    if beam == "muon" or not b or not t or I.shape[1] <= F.shape[1]:
        return
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    w = np.minimum(q, 2.0)
    invite, _ = residual(ids, q, F, b, I, t)
    if not invite:
        return
    guess = Z.get("candidate") or Z.get("first_vertex")
    if guess:
        x = np.array(guess["vertex_cm"]) - PORT
    else:
        entry = incoming(Z, beam, times)
        if not entry:
            return
        x = np.asarray(entry[0]["cut"]["xyz"]) - PORT
    if np.max(N @ (x + PORT) - H) > 0.001:
        return
    p, n, rev, *_ = water(beam)
    ix = rev[ids]
    K = neighbors(beam)
    mod = module(beam)

    def add(a):
        return np.bincount(ix, weights=a, minlength=len(p))

    R = rays(p, n, x)
    total = add(q / GAIN)
    grey = add(q * I[:, 0] / GAIN)
    sky = 0.015 * (K @ total) + (1.0 + 0.035 * total.sum()) / len(p)
    raw = np.asarray(times)[g["input_indices"]]
    agg = []
    rows = []
    clocks = []
    for call in invite:
        j = call["col"]
        assert j != t
        a = I[:, j]
        seed = add(w * a)
        i = seed > 1.0e-9
        if i.sum() < minimum_pmts() or seed.sum() < 10.0:
            continue
        u = seeds(R[0], i, seed[i] / seed.sum())
        if u is None:
            continue
        own = add(q * a / GAIN)
        obs = own + grey
        base = sky + 0.65 * (K @ (K @ grey)) + 0.15 * (K @ own)
        value = solve(R, u, x, obs, seed, base, K, mod)
        if not value:
            continue
        z, C, A, D = value
        axis = np.asarray(z["axis"])
        d = z["d"]
        L = z["length"]
        s = R[0] @ axis
        rho2 = np.maximum(0.0, R[2] ** 2 - s * s)
        at = np.clip(s - np.sqrt(rho2) / np.tan(SAT), d, d + L)
        expected = (at + 1.388 * np.sqrt(rho2 + (s - at) ** 2)) / 29.9792458
        dt = raw - expected[ix]
        weight = a * w
        order = dt.argsort()
        mid = dt[order[np.searchsorted(weight[order].cumsum(), 0.5 * weight.sum())]]
        clock = np.exp(-0.5 * ((dt - mid) / 2.0) ** 2)
        rms = np.sqrt(weight @ np.minimum(25.0, (dt - mid) ** 2) / weight.sum())
        weight = own.sum() / max(0.01, C.sum())
        z.update(
            col=j,
            time=mid,
            rms=rms,
            prior=own.sum(),
            support=call["qualify"],
            overlap=call["agree"],
            kept=call["retained"],
            sites=len(np.unique(ids[a > 1.0e-10])),
        )
        rows.append(z)
        clocks.append(clock)
        agg.append((C, A, D, own))
    if not rows:
        return
    C, A, D, O = map(np.stack, zip(*agg))
    pool = grey + O.sum(0)
    local = (K @ O.T).T
    h = np.asarray(clocks)

    def mixture(initial):
        rates = initial.copy()
        s = initial.sum(1)
        # Allow a local diffuse tail to compete using all PMTs without
        # shrinking a core to fill a gap left by an unrelated ring.
        B = sky + 0.5 * (K @ grey) + 0.2 * (K @ pool)
        for _ in range(6):
            good = pool / (B + rates.sum(0))
            mass = rates @ good
            scale = np.clip((mass + 0.5 * s) / (1.5 * s + 0.001), 0.45, 1.6)
            rates = initial * scale[:, None]
            unused = good * B
            B = sky + 0.7 * (K @ (K @ unused)) + 0.15 * unused.mean()
        f = rates / (B + rates.sum(0))
        return f[:, ix].T

    a = mixture(C)
    d = mixture(0.5 * (C + A))
    localprior = mixture(0.5 * C + 0.5 * local)
    # The relative amount of radiated energy is E - 2L under continuous
    # ionization loss plus bremsstrahlung in a length L of water.
    V = np.asarray([min(3.0, max(0.0, z["kinetic"] / (2.0 * z["length"]) - 1.0)) for z in rows])
    atm = mixture(C + D * V[:, None]) * (C / (C + D * V[:, None] + 1.0e-12))[:, ix].T
    values = np.column_stack([a, d, localprior, atm, h.T])
    assert np.isfinite(values).all() and np.min(values) >= 0.0 and np.max(values) <= 1.0 + 1.0e-9
    return dict(rows=rows, vertex=x.tolist(), tag=t), values
