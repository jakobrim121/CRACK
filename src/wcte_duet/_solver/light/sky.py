"""Search for a finite, low-energy charged track using a vertex on the measured beam.
All directions are defined in the beam frame. Times are in ns and lengths in cm.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.special import ndtr
from functools import lru_cache

C = 29.9792458
NG = 1.388
PITCH = 7.9883


@lru_cache(1)
def directions():
    """Equal solid-angle sampling of the open hemisphere and side wall."""
    j = np.arange(924, dtype=float) + 0.5
    u = 1.75 * j / len(j) - 1
    r = np.sqrt(1.0 - u * u)
    phi = np.pi * (3 - np.sqrt(5.0)) * j
    return np.stack([r * np.cos(phi), r * np.sin(phi), u], 1)


def project(x, normals, L):
    R = x - [0, 0, L]
    D = np.maximum(1.0, np.linalg.norm(R, axis=1))
    U = R / D[:, None]
    # Approximate cap acceptance with a projected disk, plus a side window.
    a = np.clip(-np.sum(U * normals, 1), 0.0, 1.0)
    return U, D, (a + 0.16 * (1 - a) ** 2) / (D * D + 6.0**2)


def proposals(U, d, area, y, ix, dt):
    """Coarse annular integral with the solid angle of the live PMTs in the denominator."""
    use = (np.abs(dt) < 3.6) & (y > 0.1)
    v = U[ix[use]]
    if len(v) < 13 or (v[:, 2] < 0.75).sum() < 9:
        return []
    w = y[use].clip(max=2.0) * np.exp(-0.5 * (dt[use] / 2.25) ** 2)
    # Thin the directional grid by the event's angular support before the dark-PMT pass.
    grid = directions()
    z = grid @ v.T
    lobe = np.clip((z - 0.76) * 10, 0, 1)
    signal = lobe @ w
    test = (signal > 11) & ((lobe @ (w * (v[:, 2] < 0.75))) > 6)
    if test.sum() == 0:
        return []
    best = np.flatnonzero(test)
    # Disfavor directions through the centre of a dense light pattern with no annular edge.
    angles = z[best]
    response = np.exp(-0.5 * ((angles - 0.91) / 0.066) ** 2)
    contrast = response @ w
    # Separate nearby peaks to avoid enumerating only shifts of one direction.
    j = best[np.argsort(-contrast)[:100]]
    pick = []
    for k in j:
        if not pick or max(grid[pick] @ grid[k]) < 0.94:
            pick.append(k)
            if len(pick) == 6:
                break
    if not pick:
        return []
    # Estimate visibility under changes in photocathode coverage.
    V = grid[pick]
    wide = np.exp(-0.5 * ((V @ U.T - 0.91) / 0.066) ** 2)
    strength = (wide[:, ix[use]] @ w) / np.sqrt(0.0005 + wide @ area)
    return V[np.argsort(-strength)[:4]]


def tune(axes, U, w):
    # Estimate centres from the data in each trial aperture. Keep the grid
    # seeds as well as the fitted direction since many rings are incomplete.
    sub = axes @ U.T
    mass = np.clip((sub - 0.75) * 14.0, 0.0, 1.0) * w
    b = mass @ U
    b /= np.maximum(1.0e-9, np.linalg.norm(b, axis=1))[:, None]
    return np.vstack([axes, b])


def evaluate(x, normal, rev, L, axis, ix, ids, residual, dt, full, em=False):
    # Light cone of a slowing pion integrated to Cherenkov threshold.
    # A local linear approximation to the two edge rays gives a smooth
    # inner profile. Include the shadow of the unlit channels in the score.
    U, D, A = project(x, normal, L)
    k = len(axis)
    opening = np.deg2rad(np.array([26, 30, 34, 38, 41.7]))
    reach = np.array([12.0, 22.0, 40.0, 72.0, 60.0])
    axis = np.repeat(axis, len(opening), axis=0)
    ang = np.tile(opening, k)[:, None]
    length = np.tile(reach, k)[:, None]
    mu = axis @ U.T
    near = np.arccos(np.clip(mu, -1.0, 1.0))
    depth = D[None, :]
    # Angular sweep from the source toward the receivers. The lost angle
    # represents the slowing part of the trajectory with diminishing yield.
    shower = ang > 0.715
    span = np.minimum(ang * 0.85, np.sin(ang) * length / depth + np.where(shower, 0.0, 0.18))
    sigma = np.sqrt((0.061**2 + (4.0 / depth) ** 2) + np.where(shower, 0.123**2, 0.050**2))
    gap = near - ang
    S = (ndtr((gap + span) / sigma) - ndtr(gap / sigma)) * A
    norm = S.sum(1, keepdims=True)
    P = S[:, ix] / np.maximum(norm, 1.0e-15)
    # Compete against the locally varying residual using an independent
    # background floor. The significance is a model contrast in charge units.
    raw, noise = full
    time = np.exp(-0.5 * (dt / 1.75) ** 2)
    gain = P * time / np.maximum(0.02, noise)
    y = np.minimum(residual, 7.0)
    amp = np.full((len(P), 1), min(y.sum(), 50.0))
    for _ in range(5):
        odds = amp * gain
        amp = ((odds / (1.0 + odds)) @ y)[:, None]
    odds = amp * gain
    ll = np.log1p(odds) @ y - amp[:, 0]
    # Highly collimated sources in one module are not well constrained.
    j = np.argmax(np.where(shower[:, 0], -np.inf, ll))
    r = odds[j] / (1.0 + odds[j])
    v = r * raw
    cap = r * y
    wt = cap.sum()
    if wt < 10:
        return
    ray = axis[j]
    c = U[ix] @ ray
    phi = U[ix] - c[:, None] * ray
    vec = phi / np.maximum(1e-9, np.linalg.norm(phi, axis=1))[:, None]
    cov = (vec.T * cap) @ vec / wt
    first = cap @ vec / wt
    asym = np.linalg.norm(first)
    long = np.linalg.eigvalsh(cov)[-1]
    # Effective number of modules and loss of contrast without the brightest one.
    weight = np.bincount(ids // 100, weights=cap)
    obs = np.bincount(ids // 100, weights=np.log1p(odds[j]) * y)
    advantage = ll[j] - ll[shower[:, 0]].max()
    dist = near[j, ix]
    rms = np.sqrt(cap @ (dist - cap @ dist / wt) ** 2 / wt)
    td = cap @ dt / wt
    ts = np.sqrt(cap @ ((dt - td) ** 2) / wt)
    predicted = (S[j] @ U) / norm[j, 0]
    centroid = cap @ U[ix] / wt
    return dict(
        gain=ll[j],
        other=advantage,
        held=ll[j] - obs.max(),
        az=asym,
        stretch=long,
        mu=ray[2],
        x=ray[0],
        y=ray[1],
        opening=np.degrees(ang[j, 0]),
        tubes=len(np.unique(ids[v >= 0.5])),
        modules=wt**2 / (weight @ weight),
        cap=wt,
        peak=weight.max() / wt,
        clock=td,
        rms=ts,
        width=np.degrees(rms),
        drift=np.linalg.norm(centroid - predicted),
        depth=L,
        signal=cap @ (dist < ang[j, 0] + 0.08) / wt,
    ), v


def search(x, normals, rev, ids, q, t, F, b, L, slope, t0, offsets=(0.0, PITCH, 2 * PITCH)):
    if not b or len(ids) < 30:
        return
    raw = F[:, 0]
    if (raw >= 0.5).sum() < minimum_pmts():
        return
    ix = rev[ids]
    residual = q * raw
    # Diffuse intensity and a minimum accidental rate. The total light
    # remaining after the hadronic fit sets the event's scale.
    noise = np.maximum(0.025, residual.clip(max=7).sum() / len(x))
    best = None
    for off in offsets:
        l = L + off
        U, D, A = project(x, normals, l)
        dt = t - t0 - slope * l - D[ix] * NG / C
        seed = proposals(U, D, A, residual, ix, dt)
        if not len(seed):
            continue
        axes = tune(seed, U[ix], residual.clip(max=2) * np.exp(-0.5 * (dt / 2.0) ** 2))
        hit = evaluate(x, normals, rev, l, axes, ix, ids, residual, dt, (raw, noise))
        if hit and (best is None or hit[0]["gain"] > best[0]["gain"]):
            best = hit
    return best
