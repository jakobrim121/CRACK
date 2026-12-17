"""Brightness and local contrast for an existing pure outgoing column.
A straight, slowing charge has an angular Jacobian at least sin(theta)/D.
Therefore direct brightness at the ray solution is at most
COEF * cap / (2*pi) * D / (D**2+100). Test a generous version allowing
vertex error, gain error and angular blur. This is conditional evidence,
not an absolute bound for a multiply scattering charge or several charges.
A second test uses pulse-height fluctuations relative to adjacent tubes.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks.edge_track import DSP, chart, module, rays, unit
from ..views.radiance_view import weighted
from ..views.radiance_view import GAIN, PORT
from ..ring_geometry import H, N
from ..tracks.channel_track import M, P, ceiling
from .pulse_law import Receivers
from ..tracks.parallax_track import SAT, contrast, photon
from ..beam.unbroken import measure as incoming
from ..decay.two_body_flight import lookup
from ..views.network_view import neighbors
from ..sharing.secondary_budget import profile
from ..tracks.held_track import seeds
from ..beam.beam_kink import water
from ..views.radiance_view import COEF, cap
from ..tracks.tail_edge import edge as full_edge


def brightness(R, u, clearance=0.0):
    r, v, d, inc, n, p, c = R
    z = r @ u
    rho = np.sqrt(np.maximum(0.001, d * d - z * z))
    wall = np.min(np.divide(c, N @ u, out=np.full(len(c), 1.0e8), where=N @ u > 1.0e-9))
    # A cone no wider than saturation reaches a given transverse
    # radius latest at the saturated opening. Shift toward the receiver
    # by one pitch for the looser test.
    latest = np.clip(z - rho / np.tan(SAT), 0.0, wall)
    distance = np.hypot(z - latest, rho)
    D = np.maximum(10.0, distance - clearance)
    facing = np.maximum(inc / d, (inc + latest * (n @ u)) / distance)
    bound = COEF / (2.0 * np.pi) * D / (D * D + 100.0)
    return bound, bound * cap(np.minimum(1.0, facing + clearance / D))


def surface_stats(R, u, h, a, signal, mod, y, B, full, dense, law, K):
    out = {}

    def save(name, array):
        j = np.bincount(mod, weights=array)
        out.update(
            {
                name: array.sum(),
                name + "_held": array.sum() - j.max(),
                name + "_pull": array.sum() / np.sqrt(1.0 + j @ j),
                name + "_modules": (j > np.log(3.0)).sum(),
            }
        )

    # Evaluate extra brightness on recorded channels after conditioning
    # on whether a pulse was observed. Compare a single source ceiling
    # with the EM profile wherever that hypothesis predicts more light.
    base = dense + B
    rough, cal = brightness(R, u)
    loose, geom = brightness(R, u, 7.9883)
    for name, bound in [
        ("upper", 1.20 * loose),
        ("surface", 1.20 * geom),
        ("flat", rough),
        ("facing", cal),
        ("beam_bright", 1.2 * h),
    ]:
        mu = base + bound
        alt = base + np.maximum(a, bound)
        lp, oc = law.split(mu, alt)
        save(name, lp - oc)
        out[name + "_extra"] = np.maximum(a - bound, 0.0).sum()
        # Quasi-Poisson tail with fixed upper ray brightness as null.
        # These descriptive excess statistics reuse observed light.
        delta = np.maximum(signal - bound, 0.0)
        out[name + "_above"] = delta.sum() / max(0.01, signal.sum())
        out[name + "_sites"] = (delta > np.sqrt(1.0 + DSP * bound)).sum()
    # For a compound Poisson PE sum Y in gain units with one-PE
    # second moment v, E[Y(Y-v)] = mu**2. Compare that estimate
    # with neighbour pairs. Symmetrize and keep the covariances.
    # Restrict to illuminated regions common to the fitted alternatives.
    v = law.disp
    P = a + h
    sel = P / (P + 2.0 * base)
    fit = sel * sel
    y0 = full

    def factors(x):
        # K excludes self. Estimate local rate fluctuation power.
        return x * x - x * (K @ x)

    obs = fit * (factors(y0) - v * y0)

    def level(x):
        return fit * factors(x)

    ze = level(a + base)
    zh = level(h + base)
    mid = 0.5 * (ze + zh)

    # Fit-independent second estimate using assigned charge only,
    # useful when the measured incident component overlaps the cone.
    def relative(s):
        return np.sum(factors(s)) / max(0.01, s @ s)

    # Compare a sharp cone with a loss of short-distance detail at
    # fixed source brightness. Conserve total PE when K is asymmetric.
    K2 = K @ K
    for name, L in [("blur", K), ("diffuse", K2)]:
        sh = L @ h
        sh *= h.sum() / max(0.001, sh.sum())
        v0 = base + h
        v1 = base + sh
        pulse, area = law.split(v0, v1)
        save(name, pulse)
        save(name + "_area", area)
        save(name + "_mark", pulse - area)
        ae = L @ a
        ae *= a.sum() / max(0.001, ae.sum())
        save(name + "_electron", law.split(base + a, base + ae)[0])
    out.update(
        e_rough=relative(a),
        h_rough=relative(h),
        rough=(np.sum(factors(signal)) - v * signal.sum())
        / max(0.01, signal @ signal - v * signal.sum()),
        coincidence=signal @ signal - v * signal.sum(),
        occupied=np.minimum(1.0, signal).sum(),
    )
    save("contrast", np.sign(ze - zh) * (obs - mid))
    # Module comparison of signal power on two spatial scales.
    for name, op in [("inner_scale", lambda x: K @ x), ("outer_scale", lambda x: K @ (K @ x))]:

        def energy(x):
            return fit * (x - op(x)) ** 2

        def noise(x):
            # Exact linear error propagation through the smoothing filter.
            A = K if name == "inner_scale" else K @ K
            return fit * v * (x - 2.0 * A.diagonal() * x + A.multiply(A) @ x)

        m0 = energy(base + h)
        m1 = energy(base + a)
        t = energy(y0) - noise(y0)
        save(name, np.sign(m1 - m0) * (t - 0.5 * (m1 + m0)))
        out[name + "_had"] = m0.sum()
        out[name + "_em"] = m1.sum()
        out[name + "_observed"] = t.sum()
    return out


def fit(R, seed, y, B):
    # Seed from robust small circles and angular containment. The scale of
    # a finite direct track has a 20% nuisance interval.
    r, v, d, inc, n, p, c = R
    sel = seed > 1.0e-9
    if sel.sum() < minimum_pmts() or seed.sum() < 8:
        return
    w = seed[sel] / seed.sum()
    u = seeds(r, sel, w)
    if u is None:
        return
    ang = np.arccos(np.clip(u @ v[sel].T, -1.0, 1.0))
    d0 = float(d[sel] @ w)
    theta = np.column_stack(
        [weighted(ang, w, 0.88), weighted(ang, w, 0.97), np.full(len(u), np.arccos(1 / 1.344))]
    ).ravel()
    inner = np.repeat(weighted(ang, w, 0.1), 3)
    axes = np.repeat(u, 3, axis=0)
    ref = np.minimum(np.arccos(1 / 1.344), theta)
    approx = d0 * np.sin(np.maximum(0.03, ref - inner)) / np.maximum(np.sin(ref), 0.1)
    best = None

    def probe(a, t, l, sp):
        nonlocal best
        from ..decay.two_body_flight import theta

        low = theta(M[sp], lookup(M[sp])[1][0] + 30.0)
        arr, _, _, length, op, _ = full_edge(R, a, np.maximum(low, t), l, sp)
        s = arr.sum(1)
        hit = y > 1.0e-10
        v = arr[:, hit] / B[hit]
        p = y[hit]
        scale = np.ones(len(arr))
        for _ in range(5):
            x = v * scale[:, None]
            scale = np.clip(((x / (1.0 + x)) @ p) / np.maximum(1.0e-9, s), 0.8, 1.2)
        score = (np.log1p(v * scale[:, None]) @ p - scale * s) / DSP
        i = int(score.argmax())
        if best is None or score[i] > best[0]:
            best = (float(score[i]), a[i], op[i], length[i], sp, scale[i])

    for sp in ("proton", "pion"):
        probe(axes, theta, np.maximum(4.0, approx), sp)
        # A diffuse conversion can have a large angular span but
        # substantially less light than a full track through this range.
        # Reopen both masses on a short branch even at negative evidence.
        probe(
            np.tile(u, (3, 1)),
            np.tile(np.minimum(np.arccos(1.0 / 1.344), weighted(ang, w, 0.84)), 3),
            np.repeat([2.0, 5.0, 12.0], len(u)),
            sp,
        )
    if not best:
        return
    for step in (0.08, 0.04, 0.04, 0.02, 0.02, 0.01, 0.01, 0.005):
        _, u, op, length, sp, amp = best
        a = chart(u)
        delta = np.vstack((np.eye(4), -np.eye(4)))
        b = unit(u + step * (delta[:, :2] @ a))
        l = length + delta[:, 3] * np.maximum(1.0, step * d0 / max(np.sin(op), 0.1))
        probe(b, op + step * delta[:, 2], np.maximum(2.0, l), sp)
    return best


def compare(R, x, mod, seed, signal, y, B, full, beam_rate, law, axis, sp, energy, K):
    i = seed > 1.0e-9
    if i.sum() < minimum_pmts() or seed.sum() < 8.0:
        return
    u0 = seeds(R[0], i, seed[i] / seed[i].sum())
    if u0 is None:
        return
    z = fit(R, seed, y, B)
    if not z:
        return
    lh, u, op, L, kind, ah = z
    h = ah * full_edge(R, u, op, L, kind)[0][0]
    U = np.vstack([u0, u])
    baseline = photon(R, U, seed, y, B)
    z = profile(R, x, U, seed, y, B, baseline)
    if not z:
        return
    le, v, d, ran, m, ae, path, ee, rad, a = z
    mh = h + B
    me = a + B

    # Per-module conditioning removes the sensitivity to a uniform
    # rescaling on each module, while retaining unlit tubes.
    def local(mu):
        return mu / np.bincount(mod, weights=mu)[mod]

    def logratio(p, q, y):
        return (y * np.log(p / q) + q - p) / DSP

    def match(mu):
        obs = y * mu / (mu + B)
        ov = np.minimum(signal, obs)
        return ov.sum() / signal.sum(), ov.sum() / max(0.01, obs.sum()), np.minimum(1.0, ov).sum()

    cov, frac, sites = match(a)
    hc, hf, hs = match(h)
    test = me + beam_rate
    null = mh + beam_rate
    pulse, occ = law.split(null, test)
    check = full * np.log(local(test) / local(null)) / DSP
    nonbeam = y * np.log(local(me) / local(mh)) / DSP

    def normalized(mu):
        return 0.98 * mu / max(mu.sum(), 1.0e-9) + 0.02 / len(mu)

    shape = signal * np.log(normalized(a) / normalized(h)) / DSP
    proj = R[0] @ u
    rho = np.sqrt(np.maximum(0.01, R[2] ** 2 - proj * proj))
    par = rho * (1.0 / np.tan(op) - 1.0 / np.tan(SAT))
    w = signal / signal.sum()
    equiv = w @ par
    cost = np.clip(u @ axis, -1.0, 1.0)
    k = M[kind] * (1.0 / np.sqrt(1.0 - (1.344 * np.cos(op)) ** -2) - 1.0)
    limit = ceiling(energy, cost, M[sp], M[kind], 16.0 * P)
    row = dict(
        hadron=kind,
        length=L,
        opening=np.degrees(op),
        gain=ah,
        theta=np.degrees(np.arccos(cost)),
        assumed=energy,
        ke=k,
        limit=float(limit),
        d=d,
        range=ran,
        m=m,
        path=path,
        e_gain=ae,
        energy=ee,
        radiated=rad,
        group=signal.sum(),
        light=h.sum(),
        em=a.sum(),
        ec=cov,
        ep=frac,
        es=sites,
        hc=hc,
        hp=hf,
        hs=hs,
        shift=equiv,
        spread=np.sqrt(w @ ((par - equiv) ** 2)),
        cosine=u @ v,
        excess=le - lh,
        baseline=(baseline[0] - lh if baseline else -1.0e8),
    )
    for name, vals in dict(
        full=pulse,
        area=occ,
        mark=pulse - occ,
        local=check,
        inner=nonbeam,
        shape=shape,
        raw=logratio(me, mh, y),
        need=logratio(me, B, y),
        direct=logratio(mh, B, y),
    ).items():
        row[name], row[name + "_held"], row[name + "_pull"] = contrast(vals, y, mod)
    assert abs(row["raw"] - row["excess"]) < 1.0e-4
    row.update(surface_stats(R, u, h, a, signal, mod, y, B, full, beam_rate, law, K))
    return row


def measure(Z, beam, times, F, b):
    if not b or beam == "muon" or not 3 <= F.shape[1] <= 5:
        return
    a = incoming(Z, beam, times)
    if not a:
        return
    cut = a[0]["cut"]
    g = Z["groups"]
    p, n, rev, *_ = water(beam)
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.any(N @ (x + PORT) > H + 0.001):
        return
    axis = np.asarray(cut["tangent"])
    shift = axis @ (x + PORT - np.asarray(cut["xyz"]))
    rg, E, _ = lookup(M[beam])
    ki = np.interp(cut["rg"] - max(0.0, cut["length"] + shift), rg, E)
    R = rays(p, n, x)
    K = neighbors(beam)
    mod = module(beam)
    q = g["charges"]
    ids = g["pmt_ids"]
    ix = rev[ids]
    assert np.all(ix >= 0)

    def pool(v):
        return np.bincount(ix, weights=v, minlength=len(p))

    full = pool(q / GAIN)
    y = pool(q * np.maximum(0.0, 1.0 - F[:, b]) / GAIN)
    law = Receivers(pool(q))
    main = np.maximum(0.0, full - y)
    dense = 0.50 * main + 0.45 * (K @ main) + 0.05 * main.mean()
    rows = []
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        signal = pool(q * F[:, j] / GAIN)
        seed = pool(np.minimum(q, 2.0) * F[:, j])
        rest = np.maximum(0.0, y - signal)
        B = 0.90 * (K @ rest) + (0.10 * rest.sum() + 1.0) / len(y)
        r = compare(R, x, mod, seed, signal, y, B, full, dense, law, axis, beam, ki, K)
        if r:
            rows.append(dict(j=j, tag=b, groups=F.shape[1] - 1, offset=shift, **r))
    if rows:
        return dict(rows=rows, tag=b), None
