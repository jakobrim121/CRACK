"""Does a naturally stopping beam require an abrupt angular discontinuity?
Fit the unpartitioned PE on all PMTs, exposing two sides of the kink.
Fit a known species, marginalize ordinary MCS kicks and search only over depth.
The last stopping signal itself cannot be a new in-flight vertex.
"""

from ..beam.unbroken import basis, measure as initial, DSP
from ..views.radiance_view import GAIN, COEF, cap, PORT
from ..views.ranging_view import optics
from ..beam.beam_kink import water
from ..ring_geometry import assess, H, N
from ..views.network_view import unit
import numpy as np


class Trajectory:
    def __init__(self, beam, R):
        self.R = R
        p, n, rev, *_ = water(beam)
        ran, var, theta = optics(beam)
        self.p = p
        self.n = n
        self.rev = rev
        self.d = min(16, max(4, int(np.ceil(R / 8.0))))
        d = self.d
        k = 2 * d * int(np.ceil(R / (6.0 * d)))
        ds = R / k
        t = ds * (np.arange(k) + 0.5)
        self.ds = ds
        self.knots = R / d * (np.arange(d) + 0.5)
        self.opening = np.interp(R - t, ran, theta)
        self.kopen = np.interp(R - self.knots, ran, theta)
        self.cut = np.searchsorted(t, self.knots)
        self.k = k
        self.A = np.c_[np.ones(k), t[:, None] >= self.knots]
        power = np.maximum(1.0e-10, -np.diff(np.interp(R - R / d * np.arange(d + 1), ran, var)))
        self.sig = np.r_[np.repeat(np.r_[3.0, 0.03, np.sqrt(power)], 2), 0.008]
        self.w2 = 0.020**2 + 0.25 * power[np.minimum(d - 1, (t * d / R).astype(int))]
        self.start = np.arange(2 * d + 5)
        self.a2 = 1.925**2 + 2.0**2
        self.r2 = np.sum(p * p, 1)
        self.proj = np.sum(n * p, 1)

    def frame(self, b):
        ev = self.A @ b[1:]
        direction = unit(np.column_stack((ev, np.ones(self.k))))
        sites = np.r_[b[0], 0.0] + self.ds * (np.cumsum(direction, axis=0) - 0.5 * direction)
        return sites, direction

    def exposure(self, x, coarse=False):
        # Update directions, positions and receiver solid angles at every
        # likelihood step. In the Fisher step only freeze the slow changes
        # of angular width and the PMT sensitivity with source coordinates.
        b = x[:-1].reshape(-1, 2)
        X, U = self.frame(b)
        p = self.p
        n = self.n
        rr = np.maximum(0.25, self.r2 + (X * X).sum(1)[:, None] - 2.0 * X @ p.T)
        c = (U @ p.T - (U * X).sum(1)[:, None]) / np.sqrt(rr)
        op = self.opening + x[-1]
        w = self.w2[:, None] + self.a2 / rr
        i, j = np.nonzero(abs(c - np.cos(op[:, None])) < 6.5 * np.sqrt(w))
        r = np.sqrt(rr[i, j])
        inc = ((X[i] * n[j]).sum(1) - self.proj[j]) / r
        g = np.arccos(np.clip(c[i, j], -1.0, 1.0)) - op[i]
        iv = 1.0 / w[i, j]
        weights = (
            self.ds
            * COEF
            * np.sin(self.opening[i])
            * cap(inc)
            * np.sqrt(iv)
            / ((2.0 * np.pi) ** 1.5 * (r * r + 100.0))
        )
        mu = weights * np.exp(-0.5 * g * g * iv)
        S = np.bincount(j, weights=mu, minlength=len(p))
        return S, (i, j, g, mu, iv, r, c[i, j], X, U)

    def jac(self, fields):
        i, j, g, mu, iv, r, c, X, U = fields
        # d cos(theta) / d direction and d cos(theta) / d position.
        # At each ray integrate all downstream translations from each tilt.
        u = (self.p[j] - X[i]) / r[:, None]
        h = (mu * g * iv) / np.sqrt(np.maximum(1.0e-10, 1.0 - c * c))
        a = h[:, None] * (u - c[:, None] * U[i])
        b = (h / r)[:, None] * (c[:, None] * u - U[i])
        # Triangular summation of position changes using a reverse scan.
        # First combine repeated PMTs in each optical step (one ray per PMT).
        n = len(self.p)
        D = np.zeros((self.k, n, 3))
        D[i, j] = b
        pre = D.sum(0)[:, :2]
        E = self.ds * (np.cumsum(D[::-1], axis=0)[::-1] - 0.5 * D)
        E[i, j] += a
        E = (E - U[:, None, :] * np.einsum("kna,ka->kn", E, U)[:, :, None]) * U[:, 2, None, None]
        J = (self.A.T @ np.ascontiguousarray(E[:, :, :2]).reshape(self.k, -1)).reshape(
            self.d + 1, n, 2
        )
        return np.column_stack(
            (
                pre,
                J.transpose(1, 0, 2).reshape(n, -1),
                np.bincount(j, weights=mu * g * iv, minlength=n),
            )
        )

    def optimize(self, y, X, sig, x0=None, steps=10):
        m = len(sig)
        lo = np.r_[np.full(m, -np.inf), 0.8, 0.008, 0.0]
        hi = np.r_[np.full(m, np.inf), 1.2, 1.0, 1.5]
        w = np.r_[np.zeros(m), 1.0, 0.05, 0.2] if x0 is None else np.r_[x0[:m] / sig, x0[m:]]
        reg = np.r_[np.ones(m), 1.0 / 0.15**2, 0.0, 0.0]
        ref = np.r_[np.zeros(m), 1.0, 0.0, 0.0]

        def objective(h):
            P, a = self.exposure(h[:m] * sig)
            v = P * h[m] + X @ h[-2:]
            score = (y @ np.log(v) - v.sum()) / DSP - 0.5 * reg @ ((h - ref) ** 2)
            return score, P, a, v

        def fisher(state, w):
            val, P, a, v = state
            J = np.column_stack((self.jac(a) * sig * w[m], P, X))
            curv = np.diag(reg + 1.0e-7) + (J.T / (v * DSP)) @ J
            grad = J.T @ (y / v - 1.0) / DSP - reg * (w - ref)
            return curv, grad

        state = objective(w)
        for counter in range(steps):
            mat, r = fisher(state, w)
            free = ~(((w <= lo) & (r <= 0.0)) | ((w >= hi) & (r >= 0.0)))
            z = np.zeros_like(w)
            z[free] = np.linalg.solve(mat[np.ix_(free, free)], r[free])
            if z @ r < 0.02:
                break
            for rate in (1.0, 0.5, 0.25, 0.125):
                new = np.clip(w + rate * z, lo, hi)
                if np.linalg.norm(new[2:4] * sig[2:4]) > 0.18:
                    continue
                q = objective(new)
                if q[0] > state[0]:
                    state = q
                    w = new
                    break
            else:
                break
        score, S, a, v = state
        mat, r = fisher(state, w)
        penalty = 2.0 * np.log(np.diag(np.linalg.cholesky(mat[: m + 1, : m + 1]))).sum() - np.log(
            reg[m]
        )
        point = np.r_[w[:m] * sig, w[m:]]
        return dict(
            score=score - 0.5 * penalty,
            peak=score,
            w=w,
            mat=mat,
            point=point,
            signal=S * w[m],
            data=a,
            v=v,
            amp=w[m],
            cost=w[:m] @ w[:m],
        )


def proposals(problem, y, X):
    M = problem
    sc = M.sig
    original = M.optimize(y, X, sc)
    w = original["w"]
    h = w[: len(sc)]
    cov = np.linalg.inv(original["mat"])[: len(sc), : len(sc)]
    reg = np.arange(M.d)
    shifts = []
    I = np.eye(2)
    for j in reg:
        pair = 4 + 2 * j + np.arange(2)
        for scale in (0.06, 0.18):
            # Rank candidate locations by the density ratio of two isotropic
            # Gaussian kick priors integrated over the unbroken posterior.
            z = scale / sc[pair]
            U = I + (I - cov[np.ix_(pair, pair)]) * np.outer(z, z)
            a = h[pair] * z
            rr = np.linalg.solve(U, a)
            val = 0.5 * (a @ rr - 2.0 * np.log(np.diag(np.linalg.cholesky(U))).sum())
            new = sc.copy()
            new[pair] = np.hypot(sc[pair], scale)
            x = (h + cov[:, pair] @ (rr * z)) * sc
            shifts.append((float(val), int(j), scale, new, np.r_[x, w[-3:]]))
    return original, sorted(shifts, key=lambda r: -r[0])


def scan(beam, R, y, ids, q, smooth):
    X = basis(beam, y)
    M = Trajectory(beam, R)
    null, sh = proposals(M, y, X)
    root = dict(
        length=R,
        base=null["score"],
        cost=null["cost"],
        power=null["signal"].sum(),
        linear=sh[0][0],
        best_depth=M.knots[sh[0][1]],
        trials=len(sh),
    )
    sel = []
    tried = set()
    for score, j, sd, sc, x0 in sh:
        if j in tried:
            continue
        tried.add(j)
        if np.linalg.norm(x0[4 + j * 2 : 6 + j * 2]) > 0.7:
            x0 = null["point"]
        fit = M.optimize(y, X, sc, x0, steps=8)
        sel.append((fit["score"], int(j), sd, fit))
        if len(sel) >= 3:
            break
    alt, j, sd, t = max(sel, key=lambda val: val[0])
    idx, pm, g, rate, iv, r, c, xyz, direction = t["data"]
    hit = M.rev[ids]
    m = len(y)

    ii = M.cut[j]
    L = M.knots[j]
    a = direction[ii - 1]
    b = direction[ii]
    center = xyz[ii] - 0.5 * M.ds * b + PORT
    if np.max((xyz + PORT) @ N.T - H) > 0.0 or np.max(center @ N.T - H) > 0.0:
        return root, None
    open0 = M.kopen[j] + t["point"][-4]
    if not 0.0 < open0 < np.arccos(1 / 1.344):
        return root, None
    geo = assess(center, a, b, np.degrees(open0), np.degrees(open0), disks=False)
    mask = idx < ii
    start = t["amp"] * np.bincount(pm[mask], weights=rate[mask], minlength=m)
    end = np.maximum(0.0, t["signal"] - start)
    fraction = np.c_[start, end] / t["v"][:, None]
    assert np.allclose(fraction.sum(1), t["signal"] / t["v"], atol=1.0e-10)
    support = (np.minimum(1.0, y[:, None] * fraction)).sum(0)
    obs = y @ fraction
    expect = np.r_[start.sum(), end.sum()]
    v = t["v"]
    v0 = null["v"]
    dl = (y * np.log(v / v0) + v0 - v) / DSP
    mod = np.empty(m, int)
    keys = np.flatnonzero(M.rev >= 0)
    mod[M.rev[keys]] = keys // 100
    gain = alt - null["score"]
    n = M.d

    lost = np.maximum(0.0, null["signal"] - t["signal"])
    found = np.maximum(0.0, t["signal"] - null["signal"])

    def pull(z, deficit):
        a = z / (v0 + 1.0e-9)
        q = a @ (v0 - y)
        return (-1.0 if not deficit else 1.0) * q / np.sqrt(1.0 + (a * a) @ v0 * DSP)

    dominant = np.bincount(mod, weights=dl).max()
    common = np.sum(np.minimum(y * fraction.sum(1), y))
    root.update(
        depth=L,
        angle=geo["angle_deg"],
        wall=geo["L_in_cm"],
        pitch=geo["score"],
        vertex=center.tolist(),
        incoming=a.tolist(),
        outgoing=b.tolist(),
        opening=np.degrees(open0),
        scale=sd,
        support=support.tolist(),
        charge=obs.tolist(),
        expect=expect.tolist(),
        added=found.sum(),
        removed=lost.sum(),
        smooth_ref=smooth,
        gain=gain,
        penalized=gain - np.log(2 * n),
        net=alt - smooth - np.log(2 * n),
        score=alt,
        contrast=dl.sum(),
        held=dl.sum() - dominant,
        held_score=gain - np.log(2 * n) - dominant,
        bright=pull(found, False),
        dark=pull(lost, True),
        end=(xyz[-1] + PORT + M.ds * 0.5 * direction[-1]).tolist(),
        terminal=direction[-1].tolist(),
        ambient=t["w"][-2:].tolist(),
        light=common,
        pull=float(((obs - 0.8 * expect) / np.sqrt(1.0 + 0.8 * expect * DSP)).min()),
        calibration=t["amp"],
    )
    return root, fraction[hit]


def measure(Z, beam, times):
    if beam not in ("pion", "proton"):
        return
    u = initial(Z, beam, times)
    if not u:
        return
    a, A = u
    s = a["full"]
    R = s["rg"]
    if (
        s["length"] < 12.0
        or R > s["length"] + 0.01
        or s["score"] < a["ambient"]["score"] + np.log(19.0)
    ):
        return
    if s["equiv"] < 0.25 * a["observed"] or a["delta"] > np.log(19.0):
        return
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    p, n, rev, *_ = water(beam)
    y = np.bincount(rev[ids], weights=q / GAIN, minlength=len(p))
    z, Y = scan(beam, R, y, ids, q, s["score"])
    z.update(
        under=a["delta"],
        natural=s["equiv"] / a["observed"],
        observed=a["observed"],
        opening_in=np.degrees(s["open_in"]),
    )
    return z, Y
