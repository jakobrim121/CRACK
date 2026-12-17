"""Compare alternate continuations of a beam in a single optical model.

Lengths are in cm, angles in radians and energy in MeV. Ranges are *luminous*
ranges down to Cherenkov threshold. All hypotheses use the same PE, diffuse
and neighbour fields. Source identity, beam momentum and truth are unavailable.
"""

from functools import lru_cache
import numpy as np
from ..beam.beam_kink import water
from ..beam.unbroken import basis, DSP
from ..decay.two_body_flight import PION, MU, lookup, theta, boost
from .scatter_selection import first_candidate
from ..views.radiance_view import COEF, GAIN, cap, PORT
from ..ring_geometry import towall_cm, unit

PROTON = 938.27208816
M = {"pion": PION, "proton": PROTON}


@lru_cache(3)
def tables(mass):
    r, k, p = lookup(mass)
    v = np.r_[0.0, np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(r))]
    return r, k, v, theta(mass, k)


def extent(angle, mass):
    r, k, v, t = tables(mass)
    return np.interp(angle, t, r)


def kinetic(rem, mass):
    r, k, _, _ = tables(mass)
    return np.interp(rem, r, k)


def radiant(energy, mass):
    r, k, _, _ = tables(mass)
    return np.interp(energy, k, r)


def arm(mass, r, L):
    steps = max(2, int(np.ceil(L / 3.0)))
    ds = L / steps
    s = (np.arange(steps) + 0.5) * ds
    r0, k, v, t = tables(mass)
    scale = max(1, min(10, int(np.ceil(L / 10.0))))
    h = np.linspace(0.0, L, scale + 1)
    dv = np.maximum(1.0e-10, -np.diff(np.interp(r - h, r0, v)))
    knots = 0.5 * (h[:-1] + h[1:])
    w2 = 0.25 * dv[np.minimum(scale - 1, (scale * s / L).astype(int))]
    return ds, s, np.interp(r - s, r0, t), knots, dv, w2


def hypothesis(beam, e, L, rem, child, kind, daughter=0.0, *, cosine=None):
    mass = M[beam]
    u = unit(e["incoming"])
    v = unit(e["outgoing"])
    tangent = v - u * (v @ u)
    norm = np.linalg.norm(tangent)
    transverse = (
        tangent / norm if norm > 1.0e-8 else unit(np.cross(u, np.eye(3)[np.argmin(abs(u))]))
    )
    turn = np.arccos(np.clip(u @ v, -1.0, 1.0))
    init = kinetic(rem, mass)
    if kind == "decay":
        assert beam == "pion"
        mo = MU
        ko, turn = boost(init, cosine)
        daughter = radiant(ko, MU)
    else:
        mo = mass
        if kind in ("smooth", "elastic"):
            daughter = rem
        if kind == "smooth":
            turn = 0.0
        if daughter > rem + 1.0e-7:
            return
    z = unit(u * np.cos(turn) + transverse * np.sin(turn))
    # Straight seed at the nominal port. Allow the fitted entry and pointing
    # to move in the conditional optimization below.
    if L > towall_cm(PORT, u)[0] - 0.5:
        return
    distance = towall_cm(PORT + L * u, z)[0]
    whole = min(distance, daughter)
    if kind == "decay" and child is not None:
        raise ValueError("muon must range out or exit")
    if child is not None and child > whole - 1.0:
        return
    length = whole if child is None else child
    if min(L, length, rem) < 1.5:
        return
    return dict(
        L=L,
        rem=rem,
        s=length,
        daughter=daughter,
        kind=kind,
        mo=mo,
        turn=float(turn),
        u=u,
        z=z,
        cross=np.cross(u, transverse),
        complete=child is None,
        cosine=cosine,
        ki=init,
        ko=kinetic(daughter, mo),
    )


def components(beam, h):
    a = arm(M[beam], h["rem"] + h["L"], h["L"])
    b = arm(h["mo"], h["daughter"], h["s"])
    L = h["L"]
    u, z = h["u"], h["z"]
    k = len(a[1])
    s = np.r_[a[1], L + b[1]]
    X = np.vstack([a[1][:, None] * u, L * u + b[1][:, None] * z])
    T = np.vstack([np.tile(u, (k, 1)), np.tile(z, (len(b[1]), 1))])
    d = np.r_[np.full(k, a[0]), np.full(len(b[1]), b[0])]
    opening = np.r_[a[2], b[2]]
    var = np.r_[a[5], b[5]]
    return k, s, d, X, T, opening, var, np.r_[a[3], L + b[3]], np.r_[a[4], b[4]]


def field(beam, h, pos, norm):
    k, s, d, X, T, op, var, K, V = components(beam, h)
    # Piecewise constant azimuthal perturbations. A rotation at node r
    # rotates *all* later tangents and positions about that node. Use the
    # exact three-dimensional derivatives of the measured angular residual.
    n = len(pos)
    L = h["L"]
    entries = [(-1.0, np.array([1.0, 0.0, 0.0]), 3.0), (-1.0, np.array([0.0, 1.0, 0.0]), 3.0)]
    for depth, sigma in zip(np.r_[0.0, K], np.r_[0.03, np.sqrt(V)]):
        axis = h["u"] if depth < L else h["z"]
        for vec in [h["cross"], np.cross(axis, h["cross"])]:
            entries.append((depth, vec, sigma))
    if h["kind"] in ("loss", "elastic"):
        for vec in [h["cross"], np.cross(h["z"], h["cross"])]:
            entries.append((L, vec, 0.10))
    elif h["kind"] == "decay":
        # First-order azimuth about the incident axis, preserving boost kinematics.
        entries.append((L, h["u"], 1.0))
    D = len(entries) + 1
    cd = np.zeros((len(s), 3, D))
    td = cd.copy()
    mean = np.zeros(D)
    for j, (depth, omega, sigma) in enumerate(entries):
        if depth < 0:
            cd[:, :, j] = omega * sigma
            continue
        keep = s >= depth
        anchor = min(depth, L) * h["u"] + max(0.0, depth - L) * h["z"]
        td[keep, :, j] = np.cross(omega, T[keep]) * sigma
        cd[keep, :, j] = np.cross(omega, X[keep] - anchor) * sigma
        if depth == 0.0:
            mean[j] = -np.dot(np.cross(omega, h["u"]), h["u"] - [0.0, 0.0, 1.0]) / sigma
        if j == D - 3 and h["kind"] in ("elastic", "loss"):
            assert depth == L
            mean[j] = -h["turn"] / sigma
    # Perpendicular angular residual evaluated on surveyed photocathodes.
    rr = np.maximum(0.01, (pos * pos).sum(1) + (X * X).sum(1)[:, None] - 2.0 * X @ pos.T)
    c = (T @ pos.T - (T * X).sum(1)[:, None]) / np.sqrt(rr)
    gap = np.arccos(np.clip(c, -1.0, 1.0)) - op[:, None]
    wid2 = 0.020**2 + var[:, None] + (1.925**2 + 2.0**2) / rr
    keep = np.abs(gap) < 0.14 + 7.0 * np.sqrt(wid2)
    i, j = np.nonzero(keep)
    r = np.sqrt(rr[i, j])
    w = wid2[i, j]
    iv = 1.0 / w
    g = gap[i, j]
    photon = (pos[j] - X[i]) / r[:, None]
    front = -(photon * norm[j]).sum(1)
    A = (
        d[i]
        * COEF
        * cap(front)
        * np.sin(op[i])
        * np.sqrt(iv)
        / ((2.0 * np.pi) ** 1.5 * (r * r + 100.0))
    )
    cos = c[i, j, None]
    a = (photon - cos * T[i]) / np.sqrt(np.maximum(1.0e-12, 1.0 - cos * cos))
    b = (cos * photon - T[i]) / (r[:, None] * np.sqrt(np.maximum(1.0e-12, 1.0 - cos * cos)))
    # Small angular changes enter nonlinearly in the intensity kernel.
    # Freeze incidence, distance attenuation and width during local profiling.
    # Build derivatives once, in layers, without expanding a PMT x layer x vector tensor.
    E = np.empty((len(g), D))
    for t, (lo, hi) in enumerate(
        zip(*[np.searchsorted(i, np.arange(len(s)) + off) for off in [0, 1]])
    ):
        E[lo:hi] = a[lo:hi] @ td[t] + b[lo:hi] @ cd[t]
    E[:, -1] = 0.008

    def evaluate(x, split=False):
        diff = g - E @ x
        mu = A * np.exp(-0.5 * diff**2 * iv)
        S = np.bincount(j, weights=mu, minlength=n)
        if split:
            front = i < k
            return S, np.bincount(j[front], weights=mu[front], minlength=n)
        return S, mu * diff * iv

    def jac(U):
        return np.stack([np.bincount(j, weights=U * col, minlength=n) for col in E.T], axis=1)

    return mean, evaluate, jac


def fit(beam, h, pos, norm, Y, X):
    m, f, jac = field(beam, h, pos, norm)
    d = len(m)
    low = np.r_[np.full(d, -np.inf), 0.80, 0.008, 0.0]
    high = np.r_[np.full(d, np.inf), 1.2, 1.0, 1.5]
    reg = np.r_[np.ones(d), 1.0 / 0.15**2, 0.0, 0.0]
    bias = np.r_[m, 1.0, 0.0, 0.0]
    w = np.r_[np.zeros(d), 1.0, 0.05, 0.2]

    def value(w):
        S, U = f(w[:d])
        a = S * w[d] + X @ w[-2:]
        score = (Y @ np.log(a) - a.sum()) / DSP - 0.5 * reg @ ((w - bias) ** 2)
        return score, a, S, U

    def local(w, state):
        score, a, S, U = state
        J = np.column_stack([jac(U) * w[d], S, X])
        H = np.diag(reg + 1.0e-6) + (J.T / (a * DSP)) @ J
        b = J.T @ (Y / a - 1.0) / DSP - reg * (w - bias)
        return H, b

    state = value(w)
    for k in range(9):
        H, b = local(w, state)
        ok = ~(((w <= low) & (b <= 0.0)) | ((w >= high) & (b >= 0.0)))
        step = np.zeros_like(w)
        step[ok] = np.linalg.solve(H[np.ix_(ok, ok)], b[ok])
        if step @ b < 0.02:
            break
        for size in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            z = np.clip(w + size * step, low, high)
            if np.max(np.abs(z[:4]), initial=0.0) > 5.0:
                continue
            if h["kind"] == "decay" and abs(z[d - 2]) > 1.0:
                continue
            if h["kind"] in ("elastic", "loss") and np.linalg.norm(z[d - 3 : d - 1]) > 1.5:
                continue
            trial = value(z)
            if trial[0] > state[0]:
                state, w = trial, z
                break
        else:
            break
    H, b = local(w, state)
    mode, total, S, U = state
    vol = 2.0 * np.log(np.diag(np.linalg.cholesky(H[: d + 1, : d + 1]))).sum() - np.log(reg[d])
    all_rate, prior = f(w[:d], True)
    A = w[d] * prior
    B = w[d] * (all_rate - prior)
    assert np.allclose(all_rate, S) and B.min(initial=0.0) >= -1.0e-9
    turn = h["turn"]
    if h["kind"] in ("elastic", "loss"):
        turn = float(np.hypot(turn + 0.10 * w[d - 3], 0.10 * w[d - 2]))
    record = {k: v for k, v in h.items() if k not in ["u", "z", "cross"]}
    record.update(
        score=float(mode - 0.5 * vol),
        mode=float(mode),
        volume=float(vol),
        cost=float(np.sum((w[:d] - m) ** 2)),
        adjusted=turn,
        primary=float((Y / total) @ A),
        outgoing=float((Y / total) @ B),
        pre_mu=float(A.sum()),
        post_mu=float(B.sum()),
        effective=float(np.minimum(1.0, Y * B / total).sum()),
        amp=float(w[d]),
        sky=float(w[d + 1]),
        local=float(w[d + 2]),
        iterations=k + 1,
    )
    return record, A, np.maximum(0.0, B), total


def coarse(beam, h, pos, norm, Y, B):
    # Approximate evaluation with independent half-arm angular diffusion. Only
    # used to seed the fits. All quoted scores refit the individual deflections.
    k, s, d, X, T, op, var, K, V = components(beam, h)
    rr = np.maximum(0.01, (pos * pos).sum(1) + (X * X).sum(1)[:, None] - 2.0 * X @ pos.T)
    r = np.sqrt(rr)
    c = (T @ pos.T - (T * X).sum(1)[:, None]) / r
    inc = (X @ norm.T - (pos * norm).sum(1)) / r
    gap = np.arccos(np.clip(c, -1.0, 1.0)) - op[:, None]
    w = 0.026**2 + var[:, None] + (1.925**2 + 2**2) / rr
    weights = d * COEF * np.sin(op) / (2.0 * np.pi) ** 1.5
    # Reject only backward rays far from the seed annulus.
    i, j = np.nonzero((gap**2 < 36.0 * w) & (inc > -0.8))
    a = (
        weights[i]
        * cap(inc[i, j])
        * np.exp(-0.5 * gap[i, j] ** 2 / w[i, j])
        / ((rr[i, j] + 100.0) * np.sqrt(w[i, j]))
    )
    g = np.bincount(j, weights=a, minlength=len(Y))
    return float((np.log1p(g / B) @ Y - g.sum()) / DSP)


def seeds(beam, e, t, base, kind):
    mass = M[beam]
    L = t["length"]
    s = t["out_cm"]
    rg = extent(t["theta_in"], mass)
    r2 = extent(t["theta_out"], mass)
    # Use the two independently fitted optical paths only to propose lengths
    # and ranges. Do not require that they agree with the retained measured turn.
    full = base["full"]
    cut = base["cut"]
    seen = set()
    for l in [L, cut["length"]]:
        if l < 1.5:
            continue
        for rem in [rg, full["rg"] - l, cut["rg"] - l, r2]:
            if rem < 1.5:
                continue
            if kind == "smooth":
                options = [(None, 0.0, None), (s, 0.0, None)]
            elif kind == "elastic":
                options = [(None, 0.0, None), (s, 0.0, None)]
            elif kind == "decay":
                ki = kinetic(rem, PION)
                # Include both roots for the observed lab angle and the
                # turning point. The rest-frame cosine is uniform for a pion.
                co = np.linspace(-1.0, 1.0, 401)
                _, th = boost(ki, co)
                peak = int(np.argmax(th))
                roots = [
                    co[: peak + 1][np.argmin(abs(th[: peak + 1] - t["turn"]))],
                    co[peak:][np.argmin(abs(th[peak:] - t["turn"]))],
                ]
                options = [(None, 0.0, c) for c in [*roots, -0.75, 0.0, 0.75]]
            elif kind == "loss":
                options = [
                    (c, r, None)
                    for r in (r2, full["rg"] - l, s)
                    if 1.5 <= r < rem - 1.0
                    for c in (None, s)
                ]
            else:
                raise ValueError(kind)
            for child, r, cos in options:
                h = hypothesis(beam, e, l, rem, child, kind, r, cosine=cos)
                if h is None:
                    continue
                z = tuple(round(h[k], 1) for k in ("L", "s", "rem", "daughter"))
                if z not in seen:
                    seen.add(z)
                    yield h


def measure(Z, beam, times_ns):
    if beam not in M:
        return
    W = Z["baseline"]
    q = W["geometry_q"]
    flags = first_candidate(q, beam)
    if not flags or W.get("merged"):
        return
    t = q["tests"][0]
    e = q["turns"][0]
    if beam == "pion" and flags["above_limit"]:
        return
    if beam == "proton" and t["turn"] > np.deg2rad(10.0):
        return
    if min(t["out_cm"], t["length"]) < 1.0:
        return
    from ..beam.unbroken import measure as initial

    baseline = initial(Z, beam, times_ns)
    if not baseline:
        return
    base, _ = baseline
    pos, norm, rev, *_ = water(beam)
    g = Z["groups"]
    ix = rev[g["pmt_ids"]]
    Y = np.bincount(ix, weights=g["charges"] / GAIN, minlength=len(pos))
    X = basis(beam, Y)
    B = 0.05 * X[:, 0] + 0.25 * X[:, 1]
    notes = {}
    columns = []
    modes = []
    for kind in (
        ["smooth", "decay", "elastic", "loss"] if beam == "pion" else ["smooth", "elastic", "loss"]
    ):
        a = list(seeds(beam, e, t, base, kind))
        if not a:
            continue
        scores = [coarse(beam, v, pos, norm, Y, B) for v in a]
        order = np.argsort(scores)[::-1]
        indices = [order[0]]
        # Always include the best natural trajectory if the best fit ends early.
        alt = next((j for j in order[1:] if a[j]["complete"] != a[order[0]]["complete"]), None)
        if alt is not None:
            indices.append(alt)
        for j in order[1:]:
            if len(indices) >= 3:
                break
            if all(
                max(abs(a[j][k] - a[m][k]) for k in ("rem", "L", "s", "daughter")) > 3.0
                for m in indices
            ):
                indices.append(j)
        trials = [fit(beam, a[i], pos, norm, Y, X) for i in indices]
        note, S, D, A = max(trials, key=lambda z: z[0]["score"])
        note.update(
            trials=len(a),
            best_complete=max((z[0]["score"] for z in trials if z[0]["complete"]), default=None),
        )
        notes[kind] = note
        modes.append(kind)
        columns.extend([S[ix] / A[ix], D[ix] / A[ix]])
    if not notes:
        return
    record = dict(
        models=notes,
        modes=modes,
        turn=t["turn"],
        radius=t["radius2"],
        opening_in=t["theta_in"],
        opening_out=t["theta_out"],
        distance=t["length"],
        out_cm=t["out_cm"],
        right=int(e["right"]),
        turns=len(q["turns"]),
        base=base["full"]["score"],
        cut=base["cut"]["score"],
        ambient=base["ambient"]["score"],
        sum_pe=float(Y.sum()),
        n_eff=t["n_eff"],
    )
    return record, np.column_stack(columns)
