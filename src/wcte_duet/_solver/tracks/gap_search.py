"""Find an abrupt interruption of the direct annulus inside a measured beam.
A shift of the local Cherenkov cone leaves an under-illuminated sector on one
side of the detector and overlapping emission in the opposite sector. Search
the two simultaneously, conditioning on the measured continuous path.
"""

from wcte_duet.settings import minimum_pmts
from scipy.special import ndtr
import numpy as np
from ..ring_geometry import assess, tubes
from ..beam.beam_kink import water
from ..views.radiance_view import PORT, GAIN
from functools import lru_cache

DSP = 1.0 + 1.0 / 5.113466869


@lru_cache(1)
def spacing():
    return float(np.median(tubes()[2]))


@lru_cache(1)
def grid():
    a = np.arange(16) * np.pi / 8.0
    return np.vstack([np.radians(v) * np.c_[np.cos(a), np.sin(a)] for v in (1.5, 3.0, 5.0, 8.0)])


def band(g, sigma, kick):
    # Difference of the two cumulative angular profiles. At the boundary the
    # unperturbed emission extends to g on the near arm, and from g on the far.
    # Positive for overlapping arms and negative for a missing angular band.
    return ndtr((g + 0.5 * kick) / sigma) - ndtr((g - 0.5 * kick) / sigma)


def local_scores(g, sigma, turns, mu, bg, Y, az):
    diff = band(g, sigma, turns @ az.T) * mu
    base = mu + bg
    gain = (np.log1p(diff / base) * Y - diff) / DSP
    light = (gain * (diff > 0.0)).sum(1)
    dim = (gain * (diff < 0.0)).sum(1)
    return light, dim


def gapfit(
    *,
    h0,
    H0,
    v0,
    l0,
    sc,
    root,
    az,
    ids,
    q,
    i,
    pool,
    Y,
    M,
    base,
    beam,
    L,
    R,
    ran,
    theta,
    t,
    time,
    d,
    n,
    iv,
    flux,
    optimize,
    frame=None,
    **_,
):
    s = spacing()
    ts = time / L

    midangle = np.interp(R - time, ran, theta) + h0[-2] * sc[-2] + (ts - 0.5) * h0[-1] * sc[-1]
    # Angular derivative converts a normalized light density to the
    # expectation for the full local band. Cap it at the smooth field.
    locs = np.searchsorted(t[:, 0], time)
    delta = v0[3]
    raw = pool(q) / GAIN
    from ..views.network_view import neighbors

    nonbeam = np.maximum(0.0, raw - Y)
    floor = 0.9 * (neighbors(beam) @ nonbeam) + 0.1 * nonbeam.mean() + 0.001
    cov = np.linalg.inv(H0)
    full = M * v0[1]
    choices = []
    vectors = grid()
    for j, l in enumerate(locs):
        angle = midangle[j]
        if min(time[j], L - time[j]) * np.sin(angle) < 0.5 * s:
            continue
        if l == 0 or l == len(t):
            continue
        g = 0.5 * (delta[l - 1] + delta[l])
        width = np.sqrt(0.5 * (1.0 / iv[l - 1] + 1.0 / iv[l]))
        keep = (abs(g) < 4 * width + 0.08) & (full > 0.01)
        if keep.sum() < minimum_pmts():
            continue
        m = full[keep]
        iso = v0[4] * M / n
        direct = np.maximum(1.0e-10, m - iso)
        bg = floor[keep] + iso
        x, y = local_scores(g[keep], width[keep], vectors, direct, bg, raw[keep], az[keep])
        u, v = local_scores(
            g[keep], width[keep], vectors, direct, np.full_like(m, iso), Y[keep], az[keep]
        )
        z = np.minimum(x + y, u + v)
        # Keep a paired alternative even when the maximum total is one-sided.
        pen = np.minimum.reduce((x, y, u, v, np.zeros_like(x)))
        for w in (z, z + pen):
            a = int(w.argmax())
            choices.append((float(w[a]), j, a, float(x[a]), float(y[a]), float(u[a]), float(v[a])))
    if not choices:
        return root, None
    options = sorted(choices, reverse=True)
    root.update(band=options[0][0], scanned=len(set(v[1] for v in options)))
    if options[0][0] <= 0:
        return root, None
    fits = []
    tried = set()
    for val, j, a, bright, dark, lit, unlit in options:
        if j in tried:
            continue
        tried.add(j)
        loc = 4 + 2 * j + np.arange(2)
        target = vectors[a] / sc[loc]
        # Condition all remaining Gaussian path coordinates on the proposed
        # local jump. This lets the starting direction and later light move.
        initial = h0 + cov[:, loc] @ np.linalg.solve(cov[np.ix_(loc, loc)], target - h0[loc])
        st = sc.copy()
        st[loc] = np.hypot(sc[loc], 0.060)
        h, post, H, grad, score = optimize(initial * sc / st, st, 10)
        rawscore, p, F, gap, diff, mu = post
        bend = (h[:-2] * st[:-2]).reshape(-1, 2)
        depth = time[j]
        z = locs[j]
        v = bend[j + 2]
        incoming = bend[1 : j + 2].sum(0)
        outgoing = incoming + v
        entry = (
            PORT
            + np.r_[bend[0] + bend[1] * depth + np.maximum(0.0, depth - time) @ bend[2:], depth]
        )
        opening = np.interp(R - depth, ran, theta) + h[-2] * st[-2] + (ts[j] - 0.5) * h[-1] * st[-1]
        if (
            0.0 < opening < np.arccos(1.0 / 1.344)
            and max(np.linalg.norm(incoming), np.linalg.norm(outgoing)) < 0.35
        ):
            u0 = np.r_[incoming, 1.0]
            u1 = np.r_[outgoing, 1.0]
            if frame is not None:
                x0, U = frame
                entry = x0 + U @ (entry - PORT)
                u0 = U @ u0
                u1 = U @ u1
            try:
                geo = assess(entry, u0, u1, np.degrees(opening), np.degrees(opening), disks=False)
            except ValueError as e:
                if "Outside" in str(e):
                    continue
                raise
            # Use refined solution for both charge and the contrast with the
            # unbroken alternative. Separate the dim and bright contributions.
            arms = np.stack([F[:z].sum(0), F[z:].sum(0)])
            expected = arms.sum(1)
            arms = (1.0 - diff) * arms + diff * expected[:, None] / n
            shares = base[:, None] * arms[:, i].T / p[i, None]
            assert np.allclose(shares.sum(1), base, atol=1.0e-9)

            def support(c):
                return min(
                    len(np.unique(ids[c > 1.0e-10])),
                    float(np.minimum(1.0, pool(np.maximum(1.0, q) * c)).sum()),
                )

            sites = min(map(support, shares.T))
            est = q @ shares / GAIN
            ev = expected * mu
            pull = (est * (1.0 - diff) - 0.8 * ev) / np.sqrt(1.0 + 0.8 * ev * DSP)
            y = M * p
            ll = (raw * np.log((y + floor) / (full + floor)) - y + full) / DSP
            sub = (Y * np.log(p / v0[1]) - y + full) / DSP
            rev = water(beam)[2]
            mod = np.empty(n, int)
            tag = np.flatnonzero(rev >= 0)
            mod[rev[tag]] = tag // 100

            def out(x):
                return float(x.sum() - np.bincount(mod, weights=x).max())

            pos = az @ v > 0.0
            mesh = 0.5 * (delta[z - 1] + delta[z])
            tight = abs(mesh) < (
                2.0 * np.sqrt(0.5 * (1.0 / iv[z - 1] + 1.0 / iv[z])) + 0.5 * abs(az @ v)
            )
            lit_side = pos & tight & (y > full)
            shade = (~pos) & tight & (y < full)
            gains = np.array(
                [ll[lit_side].sum(), ll[shade].sum(), sub[lit_side].sum(), sub[shade].sum()]
            )
            note = dict(
                depth=depth,
                start=j,
                opening=np.degrees(opening),
                turn=geo["angle_deg"],
                pitch=geo["score"],
                wall=geo["L_in_cm"],
                vertex=entry.tolist(),
                inside=(min(depth, L - depth) * np.sin(opening) / s),
                incoming=u0.tolist(),
                outgoing=u1.tolist(),
                bright=bright,
                dark=dark,
                lit=lit,
                unlit=unlit,
                gain=score - l0,
                raw=rawscore - v0[0],
                amplitude=val,
                evidence=score - l0 - np.log(root["scanned"]),
                sites=sites,
                pull=float(pull.min()),
                cost=mu,
                ambient=diff,
                held=out(ll),
                own=out(sub),
                whole=ll.sum(),
                primary=sub.sum(),
                contrast=gains.tolist(),
                minimum=gains.min(),
                total=gains[:2].sum(),
                capped=np.minimum(2.0, q) @ (base * np.log(p[i] / v0[1][i])),
            )
            fits.append((note, shares[:, 0]))
        if len(tried) >= 3:
            break
    if not fits:
        return root, None
    valid = [e for e in fits if e[0]["sites"] >= minimum_pmts() and e[0]["pull"] >= -2.0]
    best, first = max(valid or fits, key=lambda m: m[0]["gain"])
    root.update(candidate=best, valid=len(valid), tested=len(fits))
    return root, first[:, None]


def measure(Z, beam, times):
    from .ordered_scatter import measure as baseline

    if beam != "proton":
        return
    return baseline(Z, beam, times, investigate=gapfit)
