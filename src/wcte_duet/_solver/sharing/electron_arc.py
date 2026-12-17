"""Conditional fit of direct light from a bending electron.

Fit the track to the charge in one candidate optical group. Predict the
light on other PMTs as well. The original search saw the entire event,
so this conditional check is not an independent validation sample.
Lengths are cm, times ns, angles radians, energies MeV.
"""

import numpy as np
from ..tracks.hinge_rays import project

X0 = 36.08
GAIN = 1.0527089682369137
C = 29.9792458
NG = 1.388
N = 1.344
PORT = np.array([0.0, -42.476249695, -134.8763])
phi = np.arange(16) * np.pi / 8
planes = np.vstack([np.c_[np.cos(phi), np.zeros(16), np.sin(phi)], [[0, 1, 0], [0, -1, 0]]])
wall = np.r_[np.full(16, 153.7963), 135.71175, 135.71175]


def normal(v):
    return v / max(1.0e-10, np.linalg.norm(v))


def start(r, w):
    """Seed on the light centroid and on a well-defined circular rim."""
    vec = normal(r.T @ w)
    x = r - w @ r / w.sum()
    ev, R = np.linalg.eigh((x.T * w) @ x)
    axis = R[:, 0]
    if axis @ vec < 0:
        axis = -axis
    return [vec, axis] if axis @ vec > 0.8 and ev[0] < 0.5 * ev[1] else [vec]


def median(x, w):
    i = np.argsort(x)
    return float(x[i[np.searchsorted(w[i].cumsum(), 0.5 * w.sum())]])


def background(X, y):
    """Estimate the smooth residual field with each receiver left out."""
    i = np.flatnonzero(y > 0.001)
    d = np.sum(X * X, axis=1)
    kern = np.exp(np.minimum(0.0, (2.0 * (X @ X[i].T) - d[i] - d[:, None]) / 3200.0))
    kern[i, np.arange(len(i))] = 0.0
    return 0.018 + 0.08 * y.sum() / len(y) + kern @ np.minimum(12.0, y[i]) / 115.0


class Arc:
    """A fixed length and a sequence of correlated tangent directions.

    A small number of tangent changes approximate the random deflections
    along a continuous path. They never spawn additional rings.
    """

    def __init__(self, axis, L, flight, extent, threshold=None):
        # Approximate the mean electron loss rate by 2 MeV/cm + E/X0.
        # The default endpoint is 30 MeV above threshold. Soft late light is
        # not extrapolated as a sharp Cherenkov cone.
        ns = max(4, min(14, int(np.ceil(extent / 2.0))))
        ds = extent / ns
        s = ds * (np.arange(ns) + 0.5)
        e0 = 30.0 + 0.511 * (1.0 / np.sqrt(1.0 - N**-2) - 1.0)
        if threshold is not None:
            e0 = threshold
        e = (e0 + 2.0 * X0) * np.exp((extent - s) / X0) - 2.0 * X0
        p2 = e * (e + 1.022)
        beta2 = p2 / (e + 0.511) ** 2
        power = 13.6**2 / (beta2 * p2 * X0)
        t = np.arccos(1.0 / (N * np.sqrt(beta2)))
        right = normal(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
        up = np.cross(axis, right)
        self.extent = extent
        self.ax = axis
        self.origin = np.array([0.0, 0.0, L])
        self.offset = flight
        self.ds = ds
        self.n = 2 * ns + 3
        # Independent Gaussian angular increments at the step boundaries.
        # Coordinates 0,1 set beam depth and photon flight, then starting
        # direction and subsequent rotations, with gain in the last slot.
        self.K = np.zeros((ns, 3, self.n))
        a = np.tril(np.ones((ns, ns))) * np.r_[0.19, np.sqrt(ds * (power[:-1] + power[1:]) * 0.5)]
        self.K[:, :, 2:-1:2] = a[:, None, :] * right[None, :, None]
        self.K[:, :, 3:-1:2] = a[:, None, :] * up[None, :, None]
        self.seed = np.zeros(self.n)
        self.first = np.zeros((3, self.n))
        self.first[2, 0] = 9.0
        self.rays = np.zeros((ns, 9))
        self.rays[:, 6] = t
        self.rays[:, 7] = 0.022**2 + ds * power / 6.0
        self.rays[:, 8] = ds
        self.penalty = np.ones(self.n)
        self.penalty[1:4] = [0.0, 0.10, 0.10]
        self.bounds = np.tile([-3.5, 3.5], (self.n, 1))
        self.bounds[1] = [-flight / 20.0, (220 - flight) / 20.0]
        self.bounds[-1] = [-3.0, 3.0]

    def optical(self, x):
        a = self.ax + self.K @ x
        R = np.linalg.norm(a, axis=1)
        u = a / R[:, None]
        h = self.K - u[:, :, None] * np.sum(u[:, :, None] * self.K, axis=1)[:, None, :]
        h /= R[:, None, None]
        # Integrate unit tangents at the emission midpoints.
        flight = self.offset + 20.0 * x[1]
        origin = self.origin + [0.0, 0.0, 9.0 * x[0]] + flight * u[0]
        D = self.first + flight * h[0]
        D[:, 1] += 20.0 * u[0]
        self.rays[:, :3] = origin + self.ds * (np.cumsum(u, axis=0) - 0.5 * u)
        self.rays[:, 3:6] = u
        J = np.zeros((len(R), 7, self.n))
        J[:, :3] = D + self.ds * (np.cumsum(h, axis=0) - 0.5 * h)
        J[:, 3:6] = h
        return J, flight, origin

    def fit(self, P, idx, y, noise, boost, steps):
        """Damped local likelihood steps. Reuse the best point after a restart."""
        x = self.seed.copy()
        best = -np.inf
        damping = 1.0
        for j in range(steps):
            J, flight, o = self.optical(x)
            gap = (self.rays[:, :3] + PORT) @ planes.T - wall
            bad = gap.max(1) > 1.0
            self.rays[:, 8] = np.where(bad, 0.0, self.ds)
            F, H = project(P, self.rays, J)
            p = np.exp(0.38 * x[-1])
            f = p * F.sum(0)
            H *= p
            H[:, -1] = 0.38 * f
            # Ratio against the diffuse field at each observed PMT.
            # Sum intensity over all PMTs to include dark areas.
            prof = f[idx] * boost / noise[idx]
            penalty = 0.5 * (self.penalty * x) @ x + flight / (9.0 * X0 / 7.0)
            val = y[idx] @ np.log1p(prof) - f.sum() - penalty
            if val > best:
                best = val
                self.seed = x.copy()
                self.prediction = f
                self.source = o
                self.direction = self.rays[0, 3:6].copy()
                self.flight = flight
                h = H[idx]
                scale = boost / (noise[idx] + boost * f[idx])
                grad = h.T @ (y[idx] * scale) - H.sum(0) - self.penalty * x
                grad[1] -= 20.0 / (9.0 * X0 / 7.0)
                curve = (h.T * (y[idx] * scale**2)) @ h + np.diag(self.penalty + 0.01)
                damping = max(0.02, 0.5 * damping)
            else:
                damping *= 4.0
            delta = np.linalg.solve(curve + np.diag(damping * (1.0 + np.diag(curve))), grad)
            x = np.clip(self.seed + delta, *self.bounds.T)
            if np.linalg.norm(x - self.seed) < 0.002:
                break
        return best


def solve(P, rev, ids, q, t, frac, t0, slope, L):
    """Fit a trial using detector geometry, one measured group and the beam clock.

    P contains surveyed PMT positions and normals in the entry frame. rev
    maps measured IDs to rows of P. Return diagnostic parameters and two
    per-pulse fields, the direct fraction and time-weighted light intensity.
    """
    X = P[:, :3]
    loc = rev[ids]
    assert loc.min() >= 0
    y = np.bincount(loc, weights=q * frac / GAIN, minlength=len(X)).clip(max=15.0)
    w = np.minimum(q, 2.0) * frac
    Q = X[loc] - [0.0, 0.0, L]
    d = np.linalg.norm(Q, axis=1)
    dt = t - t0 - slope * L - NG * d / C
    wt = w * np.exp(-0.5 * (dt / 2.2) ** 2)
    if wt.sum() < 0.01:
        wt = w
    noise = background(X, y)
    boost = np.zeros(len(P))
    np.maximum.at(boost, loc, 1.55 * np.exp(-0.5 * (dt / 1.75) ** 2))
    idx = np.flatnonzero(y > 0.00001)
    # Test several visible lengths, then refine only the two best paths.
    # The flight distance is initialized by projecting PMTs back onto a
    # cone at saturation. A zero gap is a valid solution.
    plans = []
    for u in start(Q / d[:, None], wt):
        z = Q @ u
        h = np.sqrt(np.maximum(d * d - z * z, 0))
        path = median(z - h / np.sqrt(N * N - 1), wt)
        for length in [4.0, 10.0, 20.0, 35.0, 55.0]:
            flight = np.clip(path - length * 0.5, 0.0, 190.0)
            a = Arc(u, L, flight, length)
            gain = a.fit(P, idx, y, noise, boost[idx], 5)
            plans.append((gain, a))
    plans.sort(key=lambda z: -z[0])
    gain, a = max(
        [(a.fit(P, idx, y, noise, boost[idx], 16), a) for _, a in plans[:2]], key=lambda z: z[0]
    )
    r = X[loc] - a.source
    tau = t - t0 - slope * (L + 9.0 * a.seed[0]) - (a.flight + NG * np.linalg.norm(r, axis=1)) / C
    intensity = a.prediction[loc] * 1.55 * np.exp(-0.5 * (tau / 1.75) ** 2)
    prob = intensity / (noise[loc] + intensity)
    return dict(
        gain=gain,
        length=a.extent,
        expect=a.prediction.sum(),
        amp=np.exp(0.38 * a.seed[-1]),
        flight=a.flight,
        xyz=a.source.tolist(),
        direction=a.direction.tolist(),
        frac=w @ prob / w.sum(),
    ), np.c_[prob, intensity]
