"""Continuous water trajectory vs a joint angular and energy-transfer fit.
The port position and orientation are nuisance parameters. Both fits
profile range, a fractional stopping-power correction, common gain and
diffuse intensity. Distances in cm. No external momentum or truth.
"""

import numpy as np
from scipy.special import log_ndtr, logsumexp as logsumexp
from ..beam.beam_kink import water
from .stitch_path import optics, GAIN as GAIN, DSP, neighbors
from ..decay.two_body_flight import lookup
from .channel_track import M
from .hinge_rays import project

PITCH = 7.9883


def line(x, xp, yp):
    j = np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    slope = (yp[j + 1] - yp[j]) / (xp[j + 1] - xp[j])
    return yp[j] + (x - xp[j]) * slope, slope


class Path:
    def __init__(self, beam, L, R, cut=0, loss=True):
        self.beam = beam
        pos, nrm, rev, *_ = water(beam)
        self.p = np.c_[pos, nrm]
        self.r, self.v, self.theta = optics(beam)
        self.L = L
        self.R = R = max(R, L)
        self.k = k = max(4, int(np.ceil(L / 3.0)))
        self.ds = ds = L / k
        self.t = t = (np.arange(k) + 0.5) * ds
        self.cut = cut
        self.depth = cut * ds
        assert 0 <= cut < k
        self.pre = t < self.depth
        self.loss = bool(loss and cut)
        d = max(2, min(16, int(np.ceil(L / 8.0))))
        ix = np.arange(d + 1) * L / d
        s2 = np.maximum(1.0e-10, -np.diff(np.interp(R - ix, self.r, self.v)))
        nodes = 0.5 * (ix[:-1] + ix[1:])
        self.var = 0.020**2 + 0.25 * s2[np.minimum((t * d / L).astype(int), d - 1)]
        A = np.c_[np.zeros(k), np.ones(k), t[:, None] >= nodes]
        scale = np.r_[3.0, 0.030, np.sqrt(s2)]
        if cut:
            A = np.c_[A, ~self.pre]
            scale = np.r_[scale, 0.065]
        self.A = A * scale
        self.scale = scale
        self.m = m = A.shape[1] * 2
        # Conditional range prior is deliberately broad relative to the
        # grid and identical for each paired comparison.
        self.rs = max(8.0, 0.30 * R)
        self.jump = min(110.0, max(20.0, 0.50 * (R - self.depth)))
        self.n = n = m + 2 + int(self.loss)
        self.lo = np.full(n, -4.0)
        self.hi = np.full(n, 4.0)
        self.lo[m] = max(-4.0, (L - R) / self.rs)
        self.hi[m] = min(4.0, (self.r[-1] - R) / self.rs)
        if self.loss:
            self.lo[-1] = 0.0
        B = np.zeros((k, 3, n))
        B[:, 0, :m:2] = self.A
        B[:, 1, 1:m:2] = self.A
        self.U = B
        self.D = np.zeros((k, n))
        self.D[:, m] = self.rs
        self.D[:, m + 1] = 0.08 * (L - t)
        if self.loss:
            self.D[self.pre, -1] = self.jump

    def field(self, h, jacobian=True):
        # A shared spatial point at the interaction, continuous in arc length.
        raw = self.U @ h
        raw[:, 2] += 1.0
        d = np.linalg.norm(raw, axis=1)
        u = raw / d[:, None]
        pos = np.r_[3.0 * h[:2], 0.0] + self.ds * (u.cumsum(0) - 0.5 * u)
        r = self.R - self.t + self.D @ h
        if r.min() <= 0.0 or r.max() > self.r[-1]:
            return
        th, grad = line(r, self.r, self.theta)
        rays = np.column_stack([pos, u, th, self.var, np.full(self.k, self.ds)])
        J = None
        if jacobian:
            du = (self.U - u[:, :, None] * np.einsum("ki,kij->kj", u, self.U)[:, None, :]) / d[
                :, None, None
            ]
            dx = self.ds * (du.cumsum(0) - 0.5 * du)
            dx[:, 0, 0] += 3.0
            dx[:, 1, 1] += 3.0
            J = np.concatenate([dx, du, (self.D * grad[:, None])[:, None, :]], axis=1)
        F, G = project(self.p, rays, J)
        return F, G, rays

    def location(self, h):
        r, k, _ = lookup(M[self.beam])
        m = self.m
        stop = 1.0 + 0.08 * h[m + 1]
        rem = self.R - self.L + h[m] * self.rs
        down = rem + (self.L - self.depth) * stop
        up = down + (h[self.n - 1] * self.jump if self.loss else 0.0)
        a, b = np.interp([up, down], r, k)
        u, v = np.interp([up, down], self.r, self.theta)
        return dict(
            kinetic=b,
            margin=b - k[0],
            loss=a - b,
            opening=np.degrees(u - v),
            end_range=rem,
            stop=stop,
            range=up + self.depth * stop,
            depth=self.depth,
            length=self.L,
        )

    def initial(self, smooth=None, impulse=0.0):
        w = np.zeros(self.n + 3)
        w[-3:] = [1.0, 0.05, 0.15]
        if smooth is not None:
            obj = smooth["obj"]
            x = smooth["w"]
            m = obj.m
            assert not obj.cut and obj.L == self.L
            w[:m] = x[:m]
            w[self.m : self.m + 2] = x[m : m + 2]
            w[-3:] = x[-3:]
            if self.loss and impulse:
                dx = min(
                    impulse,
                    max(
                        0.0,
                        self.r[-1] - self.R - w[self.m] * self.rs - 0.08 * self.L * w[self.m + 1],
                    ),
                )
                w[self.m + 2] = dx / self.jump
                # Recenter without changing the end point of the track.
                w[self.m] -= min(w[self.m] - self.lo[self.m], dx * self.depth / (self.rs * self.L))
        return w

    def fit(self, data, smooth=None, impulse=0.0, iterations=10, start=None):
        y, X, B = data
        n = self.n
        low = np.r_[self.lo, 0.77, 0.004, 0.0]
        high = np.r_[self.hi, 1.25, 1.0, 1.5]
        prior = np.r_[np.ones(n), 1.0 / 0.15**2, 0.0, 0.0]
        center = np.r_[np.zeros(n), 1.0, 0.0, 0.0]

        def evaluate(w):
            output = self.field(w[:n])
            if output is None:
                return
            F, G, rays = output
            S = F.sum(0)
            m = S * w[n] + X @ w[-2:] + B
            score = (y @ np.log(m) - m.sum()) / DSP - 0.5 * prior @ ((w - center) ** 2)
            return score, m, F, G, S, rays

        def system(w, state):
            value, m, F, G, S, rays = state
            J = np.column_stack([G * w[n], S, X])
            g = J.T @ (y / m - 1.0) / DSP - prior * (w - center)
            H = (J.T / (m * DSP)) @ J + np.diag(prior + 1.0e-7)
            return H, g

        w = self.initial(smooth, impulse) if start is None else np.clip(start, low, high)
        state = evaluate(w)
        if state is None:
            return
        for it in range(iterations):
            H, g = system(w, state)
            bound = ((w <= low + 1.0e-12) & (g <= 0.0)) | ((w >= high - 1.0e-12) & (g >= 0.0))
            for _ in range(4):
                free = ~bound
                step = np.zeros_like(w)
                step[free] = np.linalg.solve(H[np.ix_(free, free)], g[free])
                hold = ((w <= low + 1.0e-12) & (step < 0.0)) | (
                    (w >= high - 1.0e-12) & (step > 0.0)
                )
                if not np.any(hold & free):
                    break
                bound |= hold
            if g @ step < 0.015:
                break
            for rate in (1.0, 0.5, 0.25, 0.125, 0.0625):
                new = np.clip(w + rate * step, low, high)
                test = evaluate(new)
                if test is not None and test[0] > state[0]:
                    w, state = new, test
                    break
            else:
                break
        H, g = system(w, state)
        value, m, F, G, S, rays = state
        K = H[: n + 1, : n + 1]
        volume = 2.0 * np.log(np.diag(np.linalg.cholesky(K))).sum() - np.log(prior[n])
        val = value - 0.5 * volume
        if self.loss:
            # Approximate half-normal evidence including boundary curvature.
            j = n - 1
            p = np.linalg.inv(K)[j, j]
            s = g[j] if w[j] == 0.0 else 0.0
            val += np.log(2.0) + 0.5 * s * s * p + log_ndtr(w[j] / np.sqrt(p) + s * np.sqrt(p))
        meta = self.location(w)
        turn = 0.0
        if self.cut:
            # Exclude the ordinary diffusion kicks on either side.
            v0 = rays[self.cut, 3:6]
            v1 = v0 / v0[2] - np.r_[0.065 * w[self.m - 2 : self.m], 0.0]
            turn = np.degrees(np.arccos(np.clip(v0 @ v1 / np.linalg.norm(v1), -1.0, 1.0)))
        meta.update(
            turn=turn,
            amp=w[n],
            cost=w[:n] @ w[:n],
            sky=w[-2],
            local=w[-1],
            score=val,
            mode=value,
            iterations=it + 1,
            expect=S.sum() * w[n],
            entry=np.linalg.norm(w[:2]) * 3.0,
            direction=np.degrees(np.arccos(rays[0, 5])),
        )
        return dict(obj=self, w=w, z=meta, mu=m, light=F * w[n], rays=rays)


def background(beam, raw, other):
    # Leave the unassigned component in the data. Constrain its smooth
    # rates with a disjoint set of other PMTs. Any identified secondaries
    # have the same rates in competing models.
    K = neighbors(beam)
    B = 0.5 * other + 0.4 * (K @ other) + 0.1 * other.mean()
    pool = np.maximum(0.0, raw - other)
    X = np.column_stack([np.full(len(raw), max(0.002, pool.mean())), K @ pool])
    return raw, X, B
