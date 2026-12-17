"""Test a truncated incoming path against natural fading and exit.
This creates a vertex proxy only. It cannot claim a second ring or identify the cause of the endpoint.
"""

from wcte_duet.settings import minimum_pmts
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp
from ..beam.beam_kink import water
from ..beam_material import stopping, scattering_power
from .radiance_view import COEF, GAIN, cap, PORT
from ..ring_geometry import towall_cm


@lru_cache(2)
def library(beam):
    pos, norm, rev, _, _, _ = water(beam)
    mass = {"proton": 938.27208816, "pion": 139.57039}[beam]
    threshold = mass * (1 / np.sqrt(1 - 1.344**-2) - 1)
    # Include natural fading all the way to the optical threshold.
    E = np.geomspace(threshold, 3000.0, 4097)
    mid = 0.5 * (E[1:] + E[:-1])
    dx = np.diff(E) / stopping(mid, mass)
    L = np.r_[0.0, np.cumsum(dx)] / 10.0
    V = np.r_[0.0, np.cumsum(scattering_power(mid, mass) * dx)]
    T = np.arccos(np.clip(1.0 / (1.344 * np.sqrt(1 - (mass / (mass + E)) ** 2)), 0.0, 1.0))
    wall = float(towall_cm(PORT, [0.0, 0.0, 1.0])[0])
    maxR = L[-1]
    rgrid = np.unique(
        np.minimum(np.r_[np.arange(4, 305, 6.0), np.geomspace(307, max(307, maxR), 14)], maxR)
    )
    z = pos[:, 2]
    rho = np.hypot(*pos[:, :2].T)
    s = np.arange(0.75, wall, 1.5)[:, None]
    v = z - s
    d2 = np.maximum(0.1, rho * rho + v * v)
    d = np.sqrt(d2)
    inc = (norm[:, 2] * s - (pos * norm).sum(1)) / d
    angle = np.arctan2(rho, v)
    term = COEF * cap(inc) / (d2 + 100.0) / (2 * np.pi) ** 1.5
    slope = v / d2
    vx = (1.925**2 + 2**2) / d2 + 0.020**2
    # Random angle along the incoming trajectory at each depth. The photon
    # displacement has a component correlated with this tangent.
    prop = 1 + slope * s + (slope * s) ** 2 / 3
    out = []
    ranges = []
    ends = []
    at_limit = []
    linked = []
    for r in rgrid:
        t = np.maximum(0.0, r - s)
        theta = np.interp(t, L, T)
        sigma2 = vx + (np.interp(r, L, V) - np.interp(t, L, V)) * prop
        mu = (
            term
            * np.sin(theta)
            * np.exp(-0.5 * (angle - theta) ** 2 / sigma2)
            / np.sqrt(sigma2)
            * np.clip(r - s + 0.75, 0.0, 1.5)
        )
        full = min(wall, r)
        lens = np.r_[np.arange(3, full - 1.49, 3.0), full]
        rows = np.clip(np.rint(lens / 1.5).astype(int) - 1, 0, len(s) - 1)
        out.extend(mu.cumsum(0)[rows])
        ranges.extend([r] * len(lens))
        ends.extend(lens)
        at_limit.extend([False] * (len(lens) - 1) + [True])
        linked.extend([len(out) - 1] * len(lens))
    B = np.array(out, dtype=np.float32)
    # A conditional likelihood uses a uniform indirect component for the
    # assigned beam. Unknown amplitude and diffuse fraction are profiled.
    direct = B / np.maximum(B.sum(1)[:, None], 0.00001)
    grid = [0.025, 0.10, 0.25, 0.50]
    logs = np.ascontiguousarray(
        np.vstack([np.log((1.0 - b) * len(pos) * direct + b) for b in grid])
    )
    return (
        B,
        logs,
        np.array(ranges),
        np.array(ends),
        np.array(at_limit),
        np.array(linked),
        rev,
        wall,
    )


def examine(W, beam):
    b = W["beam_column"]
    if beam not in ("pion", "proton") or not b:
        return
    g = W["groups"]
    F = g["fractions"]
    ids = g["pmt_ids"]
    q = g["charges"]
    f = F[:, b]
    B, logs, R, L, limit, linked, rev, wall = library(beam)
    i = rev[ids]
    if len(np.unique(i[f > 1.0e-10])) < minimum_pmts():
        return

    def pool(a):
        return np.bincount(i, weights=a, minlength=B.shape[1])

    y = pool(q) / GAIN
    n = pool(q * f) / GAIN
    wt = pool(np.minimum(q, 2.0) * f)
    # Compare shape-only and compound-Poisson log likelihood. The bounded
    # direct yield term guards against tiny extents on a bright ring.
    dispersion = 1 + 1.0 / 5.113466869
    vals = (
        (logs @ np.stack((wt, n / dispersion), 1).astype(np.float32))
        .reshape(-1, len(R), 2)
        .astype(float)
    )
    output = {}
    for k in [0, 1, 2]:
        raw = vals[:, :, min(k, 1)]
        if k == 2:
            frac = np.array([0.025, 0.10, 0.25, 0.50])[:, None]
            pred = B.sum(1)[None, :] / (1.0 - frac)
            pred = np.clip(n.sum(), 0.8 * pred, 1.2 * pred)
            raw = (
                raw
                + (n.sum() * np.log(np.maximum(pred, 1.0e-6) / n.sum()) + n.sum() - pred)
                / dispersion
            )
        score = raw.max(0)
        # Each range has a continuous truncation alternative with a uniform
        # length measure and a point mass at an untruncated natural endpoint.
        lognorm = np.log(np.maximum(1.0, np.minimum(wall, R) / 3.0 - 1))
        ll = score - lognorm
        ll[limit] = -np.inf
        bf = logsumexp(ll) - logsumexp(score[limit])
        post = np.exp(ll - logsumexp(ll))
        c = np.argsort(L)
        cdf = post[c].cumsum()
        l0, l1, l2 = L[c[np.searchsorted(cdf, [0.16, 0.50, 0.84])]]
        j = int(np.argmax(ll))
        z = linked[j]
        # If the measured light had really gone to the natural endpoint,
        # the tail would also be present on *all* digits, even if unassigned.
        a = B[j].astype(float)
        delta = np.maximum(B[z] - B[j], 0.0).astype(float)

        # Strong pre-existing direct signal has high noise. Project the
        # possible extra mean on its expected inverse-variance weighted shape.
        def test(floor):
            u = delta / np.maximum(0.01, a + delta)
            pred = floor * (a + delta)
            return float((pred - y) @ u / np.sqrt(1.0 + dispersion * (pred @ (u * u))))

        stop = R[j] - L[j]
        output[["cap", "pe", "light"][k]] = dict(
            length=L[j],
            median=l1,
            lower=l0,
            upper=l2,
            peak=L[score.argmax()],
            range=R[j],
            margin=stop,
            end=L[z],
            extra=delta.sum(),
            mu=a.sum(),
            twice=float(2 * (score[j] - score[limit].max())),
            evidence=bf,
            missing=test(0.8),
            nominal=test(1.0),
            clipped=bool(L[z] == wall),
            n=float(n.sum()),
            peak_mass=float(post[abs(L - l1) <= 9].sum()),
        )
    return output
