"""Skip only PMTs whose angular factor is exactly zero in binary64.
Wrap the existing dense reference in one worker, restoring it on exit.
Audit includes all calls, even those for which no work can be saved.
"""

from contextlib import contextmanager
import numpy as np


def mask(positions, points, axes, emission):
    # For |theta - opening| >= 40 sigma, exp(-z²/2) underflows.
    # Retain an extra 1e-6 rad of margin. The original clips cosines by
    # 1e-10, so apply the same clip here, with a further dot-product pad.
    theta = emission[:, 0]
    var = emission[:, 6]
    if (var < 1.0e-14).any() or not np.isfinite(emission).all():
        return
    w = 40.0 * np.sqrt(var) + 1.0e-6
    lo = np.cos(np.minimum(np.pi, theta + w)) - 1.0e-10
    hi = np.cos(np.maximum(0.0, theta - w)) + 1.0e-10
    if (theta < 0).any() or (theta > np.pi).any():
        return
    # Work with coordinate differences to preserve precision at a PMT.
    dx = positions[None, :, 0] - points[:, None, 0]
    dy = positions[None, :, 1] - points[:, None, 1]
    dz = positions[None, :, 2] - points[:, None, 2]
    proj = dx * axes[:, 0, None] + dy * axes[:, 1, None] + dz * axes[:, 2, None]
    c = proj / np.maximum(1.0e-9, np.sqrt(dx * dx + dy * dy + dz * dz))
    if not np.isfinite(c).all():
        return
    np.clip(c, -1.0 + 1.0e-10, 1.0 - 1.0e-10, out=c)
    return ((c >= lo[:, None]) & (c <= hi[:, None])).any(0)


@contextmanager
def active():
    from ..optics.engine import initialize

    initialize()
    from ..optics.model.bridge_soft_mesh import source

    orig = source.integrate_reference

    def reduced(p, n, x, u, w, path, em):
        if not len(u) or not len(p):
            return orig(p, n, x, u, w, path, em)
        ix = mask(p, path[0], path[1], em)
        if ix is None or ix.all():
            return orig(p, n, x, u, w, path, em)
        v = np.zeros(len(p))
        g = np.zeros((len(p), 12))
        if ix.any():
            v[ix], g[ix] = orig(p[ix], n[ix], x, u, w, path, em)
        return v, g

    try:
        source.integrate_reference = reduced
        yield
    finally:
        source.integrate_reference = orig
