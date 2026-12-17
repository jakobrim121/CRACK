"""Search both sides of an existing kink for a second elastic deflection.
Conditional on a measured, profiled apex and beam. Position is continuous
at both kinks. The orientation of the established outgoing track is a free
nuisance so that a change upstream translates it without forcing it to turn.
"""

import numpy as np
from numba import njit
from scipy.special import logsumexp
from .path_duel import tables, M as M, cap, COEF, DSP, PORT, kinetic as kinetic
from ..ring_geometry import assess, unit, N, H


@njit(cache=True)
def receiver_derivatives(index, weight, slopes, n_receivers):
    """Accumulate all derivative columns in one pass over the emitting samples.

    A row contains the angular slopes for one track sample and one PMT.
    Several samples can illuminate the same PMT. Keep their summation order
    fixed, including for repeated indices. Each column has the same result
    as a separate weighted bincount without copying every strided column.
    """
    result = np.zeros((n_receivers, slopes.shape[1]))
    for row in range(len(index)):
        receiver = index[row]
        value = weight[row]
        for col in range(slopes.shape[1]):
            result[receiver, col] += value * slopes[row, col]
    return result


def grid(m, r, L):
    d = max(1, min(20, int(np.ceil(L / 6.0))))
    dt = L / d
    t = (np.arange(d * 2) + 0.5) * dt / 2.0
    knots = (np.arange(d) + 0.5) * dt
    ran, _, var, op = tables(m)
    v = np.maximum(1.0e-10, -np.diff(np.interp(r - dt * np.arange(d + 1), ran, var)))
    return t, np.full(2 * d, 0.5 * dt), knots, np.interp(r - t, ran, op), v


def axes(d, b):
    return np.stack([unit(b - d * (d @ b)), unit(np.cross(b, d))])


class Light:
    def __init__(self, model, y, X, p, n):
        h = model
        m = h["mo"]
        L = h["L"]
        self.h = h
        self.y = y
        self.X = X
        self.p = p
        self.n = n
        u, z = h["u"], h["z"]
        a, b = grid(h.get("mi", m), L + h["rem"], L), grid(m, h["daughter"], h["s"])
        A = len(a[2])
        B = len(b[2])
        self.cross = A
        t = self.t = np.r_[a[0], L + b[0]]
        self.ds = np.r_[a[1], b[1]]
        k = self.k = np.r_[a[2], L + b[2]]
        op = self.op = np.r_[a[3], b[3]]
        v = np.r_[a[4], b[4]]
        self.width = 0.02**2 + 0.25 * np.repeat(v, 2)
        self.scale = np.r_[np.repeat(np.r_[3.0, 0.03, 0.06, np.sqrt(v)], 2), 0.008, 0.008]
        # Parameters: entry x/y, initial direction, departure direction,
        # integrated MCS per slice, and shared opening correction per arm.
        self.nom = np.vstack((np.tile(u, (2 * A, 1)), np.tile(z, (2 * B, 1))))
        self.center = np.minimum(L, t[:, None]) * u + np.maximum(0.0, t[:, None] - L) * z
        self.first = t < L
        self.ix = np.arange(6, 6 + 2 * len(k)).reshape(-1, 2)
        self.depth = np.where(k < L, k, k - L)
        self.energy = np.interp(
            np.where(k < L, L + h["rem"] - k, h["daughter"] - (k - L)), *tables(m)[:2]
        )
        if h.get("mi", m) != m:
            self.energy[k < L] = np.interp(L + h["rem"] - k[k < L], *tables(h["mi"])[:2])
        self.momentum = np.sqrt(
            self.energy * (self.energy + 2.0 * np.where(k < L, h.get("mi", m), m))
        )
        d = len(self.scale)
        V = np.zeros((len(t), 3, d))
        U = V.copy()
        V[:, :, :2] = np.eye(3)[:, :2]
        for i, k0 in enumerate(np.r_[0.0, L, k]):
            incoming = k0 < L
            D = u if incoming else z
            e = axes(D, h["cross"])
            w = slice(2 + 2 * i, 4 + 2 * i)
            U[(t >= k0) & (self.first == incoming), :, w] = e.T
            end = np.minimum(t, L) if incoming else t
            V[:, :, w] = np.maximum(0.0, end - k0)[:, None, None] * e.T
        self.V = V
        self.U = U
        self.prior = np.zeros(d)
        self.prior[2:4] = -axes(u, h["cross"]) @ (u - [0.0, 0.0, 1.0])
        # Linearize ray direction only. Evaluate the angular intensity
        # at the full displacement for every Newton trial.
        c = self.center
        T = self.nom
        rr = np.maximum(0.01, (p * p).sum(1) + (c * c).sum(1)[:, None] - 2.0 * c @ p.T)
        dot = (T @ p.T - (T * c).sum(1)[:, None]) / np.sqrt(rr)
        gap = np.arccos(np.clip(dot, -1.0, 1.0)) - op[:, None]
        w = self.width[:, None] + (1.925**2 + 2.0**2) / rr
        i, j = np.nonzero(abs(gap) < 0.20 + 6.0 * np.sqrt(w))
        self.i = i
        self.j = j
        r = np.sqrt(rr[i, j])
        self.g = gap[i, j]
        self.iv = 1.0 / w[i, j]
        ray = (p[j] - c[i]) / r[:, None]
        sd = np.sqrt(np.maximum(1.0e-10, 1.0 - dot[i, j, None] ** 2))
        self.coeff = (
            self.ds[i]
            * COEF
            * cap(-(ray * n[j]).sum(1))
            * np.sin(op[i])
            * np.sqrt(self.iv)
            / ((2.0 * np.pi) ** 1.5 * (r * r + 100.0))
        )
        P = (dot[i, j, None] * ray - T[i]) / r[:, None] / sd
        Q = (ray - dot[i, j, None] * T[i]) / sd
        lim = np.searchsorted(i, np.arange(len(t) + 1))
        E = np.empty((len(j), d))
        for h0, (lo, hi) in enumerate(zip(lim, lim[1:])):
            E[lo:hi] = P[lo:hi] @ V[h0] + Q[lo:hi] @ U[h0]
        E[:, -2] = self.first[i]
        E[:, -1] = ~self.first[i]
        self.E = E

    def split(self, x):
        P = self.center + self.V @ x
        D = self.nom + self.U @ x
        return P, D / np.linalg.norm(D, axis=1)[:, None]

    def bin(self, r):
        return np.bincount(self.j, weights=r, minlength=len(self.y))

    def derivatives(self, weight):
        return receiver_derivatives(self.j, weight, self.E, len(self.y))

    def field(self, x):
        r = self.g - self.E @ x
        light = self.coeff * np.exp(-0.5 * r * r * self.iv)
        return self.bin(light), light, r

    def optimize(self, scale, x0=None, steps=10):
        d = len(scale)
        mean = np.r_[self.prior / scale, 1.0, 0.0, 0.0]
        prec = np.r_[np.ones(d), 1.0 / 0.15**2, 0.0, 0.0]
        lo = np.r_[np.full(d, -np.inf), 0.8, 0.008, 0.0]
        hi = np.r_[np.full(d, np.inf), 1.2, 1.0, 1.5]
        y = self.y
        w = np.r_[np.zeros(d), 1.0, 0.05, 0.15] if x0 is None else np.r_[x0[:d] / scale, x0[d:]]

        def state(z):
            S, r, g = self.field(z[:d] * scale)
            mu = z[d] * S + self.X @ z[-2:]
            val = (y @ np.log(mu) - mu.sum()) / DSP - 0.5 * prec @ ((z - mean) ** 2)
            return val, mu, r, S, g

        def slope(z, t):
            _, v, r, S, g = t
            a = g * r * self.iv * z[d]
            J = np.column_stack([self.derivatives(a) * scale, S, self.X])
            H = np.diag(prec + 1.0e-6) + (J.T / (v * DSP)) @ J
            return H, J.T @ (y / v - 1.0) / DSP - prec * (z - mean)

        s = state(w)
        for _ in range(steps):
            H, b = slope(w, s)
            free = ~(((w <= lo) & (b <= 0.0)) | ((w >= hi) & (b >= 0.0)))
            step = np.zeros_like(w)
            step[free] = np.linalg.solve(H[np.ix_(free, free)], b[free])
            if step @ b < 0.015:
                break
            for f in [1.0, 0.5, 0.25, 0.125, 0.0625]:
                a = np.clip(w + f * step, lo, hi)
                if np.max(abs(a[:6])) > 5.0:
                    continue
                q = state(a)
                if q[0] > s[0]:
                    w, s = a, q
                    break
            else:
                break
        H, g = slope(w, s)
        det = 2.0 * np.log(np.diag(np.linalg.cholesky(H[: d + 1, : d + 1]))).sum() - np.log(prec[d])
        return dict(
            w=w,
            x=np.r_[w[:d] * scale, w[d:]],
            H=H,
            grad=g,
            v=s[1],
            mu=s[2] * w[d],
            score=s[0] - 0.5 * det,
            peak=s[0],
        )

    def proposals(self, base):
        d = len(self.scale)
        cov = np.linalg.inv(base["H"])
        mean = base["w"] + cov @ base["grad"]
        I = np.eye(2)
        offers = []
        for j, cols in enumerate(self.ix):
            if (
                self.depth[j] < 2.0
                or (self.h["L"] if j < self.cross else self.h["s"]) - self.depth[j] < 2.0
            ):
                continue
            sig = self.scale[cols]
            mat = (I - cov[np.ix_(cols, cols)]) / np.outer(sig, sig)
            ef = np.linalg.eigvalsh(mat)
            s = mean[cols] / sig
            if ef[0] < -0.001:
                raise ValueError("indefinite information")
            # Trial transverse kicks in MeV/c. The detector model enters
            # the uncertainty and the likelihood, independently of these scales.
            for p in (35.0, 85.0):
                size = min(0.155, p / self.momentum[j])
                B = I + mat * size**2
                inc = np.linalg.solve(B, s) * size**2
                det = 2.0 * np.log(np.diag(np.linalg.cholesky(B))).sum()
                val = 0.5 * (s @ inc - det)
                new = self.scale.copy()
                new[cols] = np.hypot(sig, size)
                est = mean + cov[:, cols] @ (inc / sig)
                x0 = np.r_[
                    est[:d] * self.scale, np.clip(est[d:], [0.8, 0.008, 0.0], [1.2, 1.0, 1.5])
                ]
                if np.max(abs(x0[:6] / self.scale[:6])) > 5.0 or np.linalg.norm(x0[cols]) > 0.22:
                    x0 = base["x"]
                offers.append((val, j, p, new, x0, ef))
        return sorted(offers, key=lambda z: -z[0])


def solutions(f, base, offers, pre, raw, rev, ids):
    trials = [a for a in offers if (a[1] < f.cross) == pre]
    if not trials:
        return
    seen = set()
    opts = []
    for val, j, p, sc, x0, ef in trials:
        if j in seen:
            continue
        seen.add(j)
        q = f.optimize(sc, x0, steps=8)
        gain = q["score"] - base["score"]
        opts.append((gain, val, j, p, q, ef))
        if len(seen) >= 3:
            break
    gain, val, j, p, q, ef = max(opts, key=lambda z: z[0])
    d = len(f.scale)
    h = f.h
    t = f.k[j]
    x = q["x"][:d]
    C, D = f.split(x)
    c = 2 * j
    site = PORT + C[c] + D[c] * (t - f.t[c])
    op = np.interp(t, f.t, f.op) + x[-2 if pre else -1]
    if np.max(site @ N.T - H) > 0.0 or not 0.0 < op < np.pi / 2:
        return
    ge = assess(site, D[c], D[c + 1], np.degrees(op), np.degrees(op), disks=False)
    which = f.first[f.i] == pre
    left = which & (f.t[f.i] < t)
    A = f.bin(q["mu"] * left)
    B = f.bin(q["mu"] * (which & ~left))
    K = f.bin(q["mu"] * ~which)
    v = q["v"]
    v0 = base["v"]
    rat = np.divide(A, A + B, out=np.zeros_like(A), where=A + B > 1.0e-10)
    cols = np.c_[A, B, K] / v[:, None]
    extra = np.maximum(0.0, raw - f.y)

    def product(r, s, a):
        return (a * np.log(r / s) - r + s) / DSP

    ll = product(v, v0, f.y)
    full = product(v + extra, v0 + extra, raw)
    mod = np.empty(len(raw), int)
    unique = np.flatnonzero(rev >= 0)
    mod[rev[unique]] = unique // 100
    gainq = np.array([v[0] for v in trials])
    adj = logsumexp(gainq) - np.log(len(gainq)) - gainq.max()
    expect = np.r_[A.sum(), B.sum(), K.sum()]
    effective = np.minimum(1.0, f.y[:, None] * cols).sum(0)
    obs = f.y @ cols

    def disp(a):
        return (a @ (f.y / v0 - 1.0)) / np.sqrt(1.0 + DSP * ((a * a) / v0).sum())

    z = np.maximum(v - v0, 0.0)
    r = np.maximum(v0 - v, 0.0)
    note = dict(
        incoming=pre,
        turn=ge["angle_deg"],
        wall=ge["L_in_cm"],
        pitch=ge["score"],
        width=p,
        pt=f.momentum[j] * np.sin(np.deg2rad(ge["angle_deg"])),
        depth=f.depth[j],
        total=h["L"] if pre else h["s"],
        gain=gain,
        trials=len(trials),
        BF=gain + adj,
        conservative=gain - np.log(len(trials)),
        fast=val,
        best=gainq.max(),
        corrected=gain - val,
        low=np.degrees(1.0 / np.sqrt(max(ef[1], 1.0e-8))),
        high=np.degrees(1.0 / np.sqrt(max(ef[0], 1.0e-8))),
        score=ll.sum(),
        full=full.sum(),
        held=full.sum() - np.bincount(mod, weights=full).max(),
        signal=disp(z),
        dark=-disp(r),
        support=min(effective[:2]),
        sites=effective.tolist(),
        observed=obs.tolist(),
        expect=expect.tolist(),
        prior=base["score"],
        level=q["w"][d],
        last=base["x"][f.ix[j]].tolist(),
        opening=np.degrees(op),
        xyz=site.tolist(),
    )
    return note, np.c_[rat, cols][rev[ids]]
