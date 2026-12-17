"""Direct charged track or an initially sharp displaced electron?

For a PMT at (rho,z) in the secondary frame the emission coordinate for
an electron is z-rho*cot(theta_sat). A common photon conversion translates
the cone. A slower hadron changes theta instead. The two displacements
are identical at one radius, but generally differ across the vessel.
Profile the electron flight and path length even for a sharp electron.
Use only measured prompt hits and the surveyed geometry in cm.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.special import ndtr
from .channel_track import M, hadron, shower, strength
from .edge_track import edge, rays, chart, module, DSP
from .held_track import seeds
from ..light.photon_residue import X0
from ..beam.beam_kink import water
from ..beam.unbroken import measure as incoming
from ..views.radiance_view import COEF, GAIN, PORT, cap, weighted
from ..views.network_view import neighbors, unit
from ..ring_geometry import N, H
from ..decay.two_body_flight import lookup

SAT = np.arccos(1.0 / 1.344)


def electron(R, U, shift, length, scatter):
    """Surface integral for a saturated electron core.
    Use the leading charged particle and let the diffuse light compete
    separately. The observed range limits scattering. Include both PMT
    aperture and drift of the radiating particle.
    """
    r, v, d, inc, n, p, c = R
    U = np.atleast_2d(U)
    shift = np.atleast_1d(shift)
    length = np.atleast_1d(length)
    proj = U @ N.T
    wall = np.min(np.divide(c, proj, out=np.full_like(proj, 1.0e8), where=proj > 1.0e-10), axis=1)
    z = U @ r.T
    rho = np.sqrt(np.maximum(1.0e-9, d * d - z * z))
    L = np.maximum(0.0, np.minimum(wall - shift, length))
    start = shift[:, None]
    end = start + L[:, None]
    s = np.minimum(end, np.maximum(start, z - rho / np.tan(SAT)))
    g = np.arctan2(rho, z - start) - SAT
    h = np.arctan2(rho, z - end) - SAT
    D2 = np.maximum(1.0, (z - s) ** 2 + rho * rho)
    mu = cap((inc + s * (U @ n.T)) / np.sqrt(D2))
    gain = COEF / (2.0 * np.pi) * mu * np.sin(SAT) * D2 / ((D2 + 100.0) * rho)
    t = s - start
    # The maximum-range approximation uses ionization at 2 MeV/cm and
    # radiative attenuation over one X0. A truncated bright leading prong
    # can scatter less than the complete slowing solution.
    E = 2.0 * X0 * np.expm1(np.minimum(5.0, length / X0))
    angle = np.atleast_1d(scatter)[:, None] * 13.6 / np.maximum(5.0, E[:, None])
    f = t * (z - s) / D2
    width = np.sqrt(
        0.020**2 + (1.925**2 + 2.0**2) / D2 + (t / X0) * angle**2 * (1.0 + f + f * f / 3.0)
    )
    rate = gain * np.maximum(0.0, ndtr(h / width) - ndtr(g / width))
    return rate, L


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


def fractions(signal, total):
    return signal / np.maximum(total, 1.0e-16)


def contrast(x, y, mod):
    j = np.bincount(mod, weights=x)
    return x.sum(), x.sum() - j.max(), x.sum() / np.sqrt(1.0 + j @ j)


def analyze(R, x, mod, seed, y, B, signal, beam, ki, axis):
    take = seed > 1.0e-9
    if take.sum() < minimum_pmts() or seed.sum() < 8.0:
        return
    U = seeds(R[0], take, seed[take] / seed.sum())
    if U is None:
        return
    trial = hadron(R, U, seed, beam, ki, axis, y, B)
    if trial is None:
        return
    lh, u, hydrogen, f, L, sp, amp, k, lim, op, S = trial
    # Seed the charged competitor also from the best direct track.
    V = np.vstack((U, u))
    other = photon(R, V, seed, y, B)
    em = shower(R, V, x, y, B)
    if not other or not em:
        return
    le, v, D, s, g, scale, E = other
    lp, z, flight, energy, a, compact, A = em
    H1 = B + S
    E1 = B + E
    A1 = B + A
    amount = fractions(S, H1) * y
    overlap = np.minimum(signal, amount)
    share = np.minimum(1.0, overlap)
    if amount.sum() < 8.0 or share.sum() < 4.0:
        return

    def pair(h, t):
        return (y * np.log(h / t) + t - h) / DSP

    dist = R[2]
    Z = R[0] @ u
    rho = np.sqrt(np.maximum(1.0e-8, dist**2 - Z**2))
    p = overlap / overlap.sum()
    r = p @ rho
    # The depth displacement between the two ideal rims increases with
    # transverse radius. At the weighted mean radius it is degenerate.
    shift = rho * (1.0 / np.tan(op) - 1.0 / np.tan(SAT))
    expect = p @ shift
    lever = np.sqrt(p @ ((shift - expect) ** 2))
    _, gap, w, _, _, band = edge(R, u, op, L, sp)
    blur = band(0.14)[0]
    g0 = gap[0]
    width = w[0]
    blur *= S.sum() / max(0.001, blur.sum())
    contrast0 = pair(H1, B + blur)
    local = np.abs(g0) < 2.0 * width
    split = R[0] @ chart(u).T
    phi = np.arctan2(split[:, 0], split[:, 1])
    az = np.minimum(7, np.maximum(0, ((phi + np.pi) * 4.0 / np.pi).astype(int)))
    weights = share * local
    arcs = np.bincount(az, weights=weights, minlength=8)

    # Relative charges among active receivers are less sensitive to the
    # absolute calibration. Profile a spatially diffuse contamination.
    def spatial(h):
        prob = 0.98 * h / max(1.0e-7, h.sum()) + 0.02 / len(y)
        return signal * np.log(prob) / DSP

    direct = spatial(S)
    alt = spatial(E)
    gamma = spatial(A)
    trials = dict(
        flight=pair(H1, E1),
        cascade=pair(H1, A1),
        need=pair(H1, B),
        shape=direct - alt,
        shower=direct - gamma,
        sharp=contrast0,
    )
    result = dict(
        material=sp,
        opening=np.degrees(op),
        angle=np.degrees(np.arccos(np.clip(u @ axis, -1.0, 1.0))),
        hydrogen=hydrogen,
        length=L,
        projected=L * np.sin(op),
        assumed=ki,
        ko=k,
        ceiling=lim,
        amp=amp,
        radius=r,
        predicted_cm=expect,
        spread_cm=lever,
        conversion_cm=D,
        core=s,
        power=g,
        eamp=scale,
        soft_cm=flight,
        required=lh,
        em=le,
        extended=lp,
        direct=S.sum(),
        observed=signal.sum(),
        covered=overlap.sum() / signal.sum(),
        purity=overlap.sum() / amount.sum(),
        sites=share.sum(),
        edge=weights.sum(),
        near=weights[g0 <= 0.0].sum(),
        fronts=(arcs > 1.0).sum(),
        arc_pair=np.minimum(arcs[:4], arcs[4:]).sum(),
        outside=contrast0[(g0 > 0.0) & local].sum(),
        inside=contrast0[(g0 <= 0.0) & local].sum(),
    )
    for name, val in trials.items():
        total, held, pull = contrast(val, y, mod)
        result[name] = total
        result[name + "_held"] = held
        result[name + "_pull"] = pull
    assert abs(lh - le - result["flight"]) < 1.0e-5
    return result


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
    cut = a[0]["cut"]
    p, n, rev, *_ = water(beam)
    ids = g["pmt_ids"]
    q = g["charges"]
    ix = rev[ids]
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.any(N @ (x + PORT) > H + 0.001):
        return
    axis = np.array(cut["tangent"])
    shift = axis @ (x + PORT - np.array(cut["xyz"]))
    r, E, _ = lookup(M[beam])
    ki = np.interp(cut["rg"] - max(0.0, cut["length"] + shift), r, E)
    R = rays(p, n, x)
    K = neighbors(beam)
    mod = module(beam)

    def pool(x):
        return np.bincount(ix, weights=x, minlength=len(p))

    y = pool(q * np.maximum(0.0, 1.0 - F[:, b]) / GAIN)
    rows = []
    for link in Z["secondary_evidence"]:
        j = link["j"]
        signal = pool(q * F[:, j] / GAIN)
        seed = pool(np.minimum(2.0, q) * F[:, j])
        other = np.maximum(0.0, y - signal)
        background = 0.9 * (K @ other) + (0.1 * other.sum() + 1.0) / len(y)
        z = analyze(R, x, mod, seed, y, background, signal, beam, ki, axis)
        if z:
            rows.append(dict(j=j, linked=link["path"], immediate=link["immediate"], **z))
    if rows:
        return dict(rows=rows, shift=shift), None
