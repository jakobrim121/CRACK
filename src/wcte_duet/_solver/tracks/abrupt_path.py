"""Joint fit of a stopping trajectory, a boosted two-body pion decay,
a nuclear deflection, or an interruption with remaining luminous range.
Uses a common water path, beam-information prior and response dictionary.
Lengths cm, energies MeV. Fitted positions are relative to the beam port.
"""

from ..decay.decay_chain import Trajectory, Path, rank, optimize, material, MU as MU, PION, theta
from .natural_jump import basis, initial, water, N, H, PORT, GAIN, DSP, optics
from ..ring_geometry import towall_cm
import numpy as np

PITCH = 7.9883
PROTON = 938.27208816


def source(sp, L, more):
    # A finite trajectory can end while the final part of the
    # slowing-down curve would still be luminous.
    T = Trajectory(sp, L)
    if not more:
        return T
    r, v, a = optics(sp)
    t = L + more
    T.opening = np.interp(t - T.ds * (np.arange(T.k) + 0.5), r, a)
    T.kopen = np.interp(t - T.knots, r, a)
    power = np.maximum(1.0e-10, -np.diff(np.interp(t - np.linspace(0.0, L, T.d + 1), r, v)))
    T.sig = np.r_[np.repeat(np.r_[3.0, 0.03, np.sqrt(power)], 2), 0.008]
    T.w2 = (
        0.020**2
        + 0.25 * power[np.minimum(T.d - 1, ((np.arange(T.k) + 0.5) * T.d / T.k).astype(int))]
    )
    return T


def kink(T, fit, y, X, sp):
    m = PION if sp == "pion" else PROTON
    r, k, o, v = material(m)
    energy = np.interp(T.kopen, o, k)
    # Gaussian transverse momentum scale, with ordinary scattering retained.
    lengths = np.clip(55.0 / np.sqrt(energy * (energy + 2.0 * m)), 0.04, 0.32)
    C = np.linalg.inv(fit["mat"])
    w = fit["w"]
    order = []
    for j, s in enumerate(lengths):
        a = slice(4 + 2 * j, 6 + 2 * j)
        B = s / T.sig[a]
        V = np.eye(2) + (np.eye(2) - C[a, a]) * np.outer(B, B)
        z = w[a] * B
        val = 0.5 * (z @ np.linalg.solve(V, z) - np.linalg.slogdet(V)[1])
        order.append((val, j))
    trials = []
    for z, j in sorted(order, reverse=True)[:3]:
        a = slice(4 + 2 * j, 6 + 2 * j)
        h = T.sig.copy()
        h[a] = np.hypot(h[a], lengths[j])
        u = T.optimize(y, X, h, fit["point"], steps=8)
        trials.append((u["score"] - np.log(T.d), j, u))
    return max(trials, key=lambda f: f[0])


def fit_path(sp, ids, q, L0, cut, rg):
    m = PION if sp == "pion" else PROTON
    p, n, rev, *_ = water(sp)
    ix = rev[ids]
    y = np.bincount(ix, weights=q / GAIN, minlength=len(p))
    u = np.flatnonzero(rev >= 0)
    mod = np.zeros(len(p), int)
    mod[rev[u]] = u // 100
    X = basis(sp, y)

    def prepare(L, more):
        T = source(sp, L, more)
        f = T.optimize(y, X, T.sig, steps=7)
        return f["score"], T, f, more

    endings = sorted(
        set(
            round(L0 + d, 3)
            for d in (-PITCH, -0.4 * PITCH, 0.0, 0.4 * PITCH, PITCH)
            if L0 + d >= 10.0
        )
    )
    if not endings:
        return
    stops = [prepare(z, 0.0) for z in endings]

    def key(t):
        return t[0]

    stops.sort(key=key, reverse=True)
    # The range and endpoint of a given physical hypothesis are shared
    # by the incoming and outgoing arms. Bracket both reconstructed ends.
    short = set()
    for L in (cut, L0 - PITCH, L0 - 3.0 * PITCH, 0.75 * L0, L0):
        if L >= 10.0:
            for R in (max(L0, L + PITCH), max(rg, L + PITCH), L + 3.0 * PITCH):
                short.add((round(L, 3), round(R - L, 3)))
    cuts = [prepare(l, r) for l, r in sorted(short)]
    if not cuts:
        return
    cuts.sort(key=key, reverse=True)

    def kinks(seq):
        candidates = []
        for score, T, f, more in seq[:3]:
            value, j, v = kink(T, f, y, X, sp)
            candidates.append((value, T, v, more, j))
        return max(candidates, key=key)

    smooth = (*stops[0], None)
    bend = kinks(stops)
    stopcost = np.log(len(cuts) / len(stops))
    end = (*cuts[0], None)
    turned = kinks(cuts)

    def penalty(t):
        return (t[0] - stopcost, *t[1:])

    end = penalty(end)
    turned = penalty(turned)
    decays = []
    if sp == "pion":
        for _, T, f, _ in stops[:3]:
            options = list(rank(T, f, y))
            A = Path(sp, T.R)
            fit = optimize(A, f, y, X, options, "decay", 3)
            if fit:
                info, v, desc = fit
                decays.append((info["score"] - info["phase_cost"], T, v, 0.0, desc["j"]))

    def best(other):
        a = [("smooth", smooth)]
        if decays:
            a.append(("decay", max(decays, key=key)))
        return max(a + other, key=lambda v: v[1][0])

    null, A = best([])
    name, B = max([("bend", bend), ("end", end), ("both", turned)], key=lambda v: v[1][0])
    delta = B[0] - A[0]

    def compare(q, t):
        b = q[2]["v"]
        a = t[2]["v"]
        d = (y * np.log(b / a) - b + a) / DSP
        z = np.bincount(mod, weights=d)
        ind = b > a
        return dict(
            raw=d.sum(),
            held=d.sum() - z.max(),
            held2=d.sum() - np.sort(z)[-2:].sum(),
            bright=d[ind].sum(),
            dark=d[~ind].sum(),
            spread=np.sqrt(z @ z + 1.0),
            modules=np.sum(z > 0),
        )

    info = compare(B, A)
    r, k, o, _ = material(m)

    def details(h):
        value, T, f, more, j = h
        idx, pm, g, rate, iv, dist, c, xyz, axis = f["data"]
        x = xyz[-1] + 0.5 * T.ds * axis[-1] + PORT
        margin = np.min(H - N @ x)
        dist = towall_cm(x, axis[-1])[0] if margin >= 0.0 else 0.0
        time = 0.0
        angle = 0.0
        if j is not None:
            time = T.knots[j]
            a = T.cut[j]
            angle = np.rad2deg(np.arccos(np.clip(axis[a] @ axis[a - 1], -1.0, 1.0)))
        # Support of each physical arm above the visibility margin.
        split = T.cut[j] if j is not None else T.k
        high = T.opening[idx] >= theta(m, k[0] + 30.0)
        C = []
        for keep in [idx < split, idx >= split, (idx < split) & high, (idx >= split) & high]:
            u = np.bincount(pm[keep], weights=rate[keep], minlength=len(p)) * f["amp"] / f["v"]
            C.append(u)
        supply = y[:, None] * np.column_stack(C)
        d = dict(
            length=T.R,
            extra=more,
            depth=time,
            angle=angle,
            wall=dist,
            margin=margin,
            coverage=supply[:, :2].sum() / y.sum(),
            amp=f["amp"],
            last=np.interp(more, r, k) - k[0],
            strength=np.minimum(1.0, supply).sum(0).tolist(),
        )
        return d, np.column_stack(C)[ix]

    detail, Y = details(B)
    ref = A[2]
    idx, pm, g, rate, iv, dist, c, xyz, axis = ref["data"]
    refcov = y @ (ref["signal"] / ref["v"]) / y.sum()
    meta = dict(
        null=null,
        test=name,
        delta=delta,
        stop=smooth[0] - A[0],
        decay=max([q[0] for q in decays], default=smooth[0]) - A[0],
        bend=bend[0] - A[0],
        end=end[0] - A[0],
        both=turned[0] - A[0],
        complete_gain=max(end[0], turned[0]) - max(A[0], bend[0]),
        nshort=len(cuts),
        refcov=refcov,
        refend=A[1].R,
        estimated=L0,
        cut=cut,
        rg=rg,
        obs=y.sum(),
        **info,
        **detail,
    )
    return meta, Y


def measure(Z, beam, times):
    if beam not in ("pion", "proton"):
        return
    old = initial(Z, beam, times)
    if not old:
        return
    a = old[0]
    s = a["full"]
    L = s["rg"]
    if s["length"] < 12.0 or L > s["length"] + 0.01 or s["equiv"] < 0.25 * a["observed"]:
        return
    g = Z["groups"]
    b = a["cut"]
    return fit_path(beam, g["pmt_ids"], g["charges"], L, b["length"], b["rg"])
