"""WCTE two-rim separation for a measured vertex. Native simulation coordinates in cm.
No event data or simulation labels are read. Only the surveyed tube file is required.
"""

from . import detector_profile
from functools import lru_cache
import numpy as np

phi = np.arange(16) * np.pi / 8
N = np.vstack([np.c_[np.cos(phi), np.zeros(16), np.sin(phi)], [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
H = np.r_[np.full(16, 153.7963), 135.71175, 135.71175]


def unit(x):
    x = np.asarray(x, float)
    if x.shape != (3,) or not np.isfinite(x).all() or np.linalg.norm(x) < 1.0e-9:
        raise ValueError("Provide a finite nonzero three-vector")
    return x / np.linalg.norm(x)


@lru_cache(1)
def tubes():
    from scipy.spatial import cKDTree

    g = detector_profile.tubes()
    pos = g[:, 3:6]
    axis = g[:, 6:9]
    axis = axis / np.linalg.norm(axis, axis=1)[:, None]
    pitch = cKDTree(pos).query(pos, k=2)[0][:, 1]
    return pos, axis, pitch


def towall_cm(vertex, dirs):
    v = np.asarray(vertex, float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Invalid vertex")
    d = np.atleast_2d(dirs).astype(float)
    norm = np.linalg.norm(d, axis=1)
    if np.any(~np.isfinite(norm)) or np.min(norm) <= 0:
        raise ValueError("Invalid direction")
    gap = H - N @ v
    dot = (d / norm[:, None]) @ N.T
    if gap.min() < -1e-4:
        raise ValueError("Outside the WCTE fiducial prism")
    return np.min(
        np.divide(np.maximum(gap, 0), dot, out=np.full_like(dot, np.inf), where=dot > 1e-12), axis=1
    )


def axis_angle_deg(distance_cm, scale_cm=None):
    if scale_cm is None:
        scale_cm = float(np.median(tubes()[2]))
    if distance_cm < 0 or scale_cm <= 0:
        raise ValueError("Invalid distance or scale")
    return (
        float(2 * np.rad2deg(np.arcsin(scale_cm / (2 * distance_cm))))
        if 2 * distance_cm >= scale_cm
        else np.inf
    )


def generators(u, opening, steps=256):
    a = unit(np.cross(u, np.eye(3)[np.argmin(abs(u))]))
    ph = np.arange(steps)[:, None] * (2 * np.pi / steps)
    return np.cos(opening) * u + np.sin(opening) * (np.cos(ph) * a + np.sin(ph) * np.cross(u, a))


def residual(rays, axis, opening):
    # Shortest distance to the forward cone in units of ray length.
    gap = np.abs(np.arccos(np.clip(rays @ axis, -1.0, 1.0)) - opening)
    return np.sin(np.minimum(np.pi / 2, gap))


def rim_score(vertex, u, v, t1, t2, steps=256):
    def side(a, b, x, y):
        rays = generators(a, x, steps)
        return towall_cm(vertex, rays) * residual(rays, b, y)

    return np.array([side(u, v, t1, t2), side(v, u, t2, t1)])


def disk_set(vertex, u, opening, radius_cm=3.85, vertices=48):
    # Intersect a zero-thickness rim with a finite photocathode disk in its surveyed plane.
    # A bounding sphere rejects distant misses. A sampled polygon and centre resolve the survivors.
    pos, axis, _ = tubes()
    d = pos - np.asarray(vertex)
    D = np.linalg.norm(d, axis=1)
    ok = (np.einsum("ij,ij->i", d, axis) < 0) & (D > radius_cm)
    ids = np.flatnonzero(
        ok & (residual(d / np.maximum(D[:, None], 1.0e-9), u, opening) * D <= radius_cm)
    )
    if not ids.size:
        return set()
    n = axis[ids]
    a = np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)])
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(n, a)
    ph = np.arange(vertices)[:, None] * (2 * np.pi / vertices)
    edge = d[ids, None, :] + radius_cm * (a[:, None, :] * np.cos(ph) + b[:, None, :] * np.sin(ph))
    points = np.concatenate((edge, d[ids, None, :]), axis=1)
    gap = (points @ u) - np.linalg.norm(points, axis=2) * np.cos(opening)
    return set(ids[(gap.min(1) <= 0) & (gap.max(1) >= 0)].tolist())


def assess(
    vertex_cm,
    incident,
    outgoing,
    theta_in_deg,
    theta_out_deg,
    *,
    radius_cm=3.85,
    pitch_cm=None,
    steps=256,
    disks=True,
):
    """Evaluate the measured solution without merging it. Both axes point along particle motion."""
    if min(theta_in_deg, theta_out_deg) <= 0 or max(theta_in_deg, theta_out_deg) >= 90:
        raise ValueError("Cone half angles must be between 0 and 90 degrees")
    if radius_cm <= 0 or steps < 32:
        raise ValueError("Invalid receiver or quadrature")
    if pitch_cm is None:
        pitch_cm = float(np.median(tubes()[2]))
    if pitch_cm <= 0:
        raise ValueError("Invalid tube spacing")
    u, v = unit(incident), unit(outgoing)
    t1, t2 = np.deg2rad([theta_in_deg, theta_out_deg])
    L = towall_cm(vertex_cm, [u, v])
    width = max(2 * radius_cm, pitch_cm)
    x = rim_score(vertex_cm, u, v, t1, t2, steps)
    f = (x >= width).mean(1)
    g = np.median(x, axis=1)
    info = dict(
        angle_deg=float(np.rad2deg(np.arccos(np.clip(u @ v, -1, 1)))),
        L_in_cm=float(L[0]),
        L_out_cm=float(L[1]),
        axis_cut_deg=axis_angle_deg(min(L), width),
        pitch_cm=pitch_cm,
        scale_cm=width,
        median_min_cm=float(g.min()),
        score=float(g.min() / width),
        one_pitch=bool(g.min() >= width),
        covered_in=float(f[0]),
        covered_out=float(f[1]),
    )
    if disks:
        A = disk_set(vertex_cm, u, t1, radius_cm)
        B = disk_set(vertex_cm, v, t2, radius_cm)
        k = len(A & B)
        n = min(len(A), len(B))
        info.update(
            tubes_in=len(A), tubes_out=len(B), common=k, exclusive=(1 - k / n) if n else None
        )
    return info
