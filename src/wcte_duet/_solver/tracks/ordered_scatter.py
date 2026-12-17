"""Posterior over zero, one or two in-beam deflections.
Allow angular changes at one or two ordered depths. Retain
the primary's measured total charge on every digit. No label or energy input.
"""

from functools import lru_cache
import numpy as np
from scipy.special import logsumexp
from ..beam.beam_kink import water
from ..beam.beam_profile import profile
from ..views.radiance_view import cap, PORT, COEF, GAIN
from ..ring_geometry import assess
from ..views.ranging_view import optics

DSP = 1.0 + 1.0 / 5.113466869
WIDTHS = (0.030, 0.060, 0.120)


@lru_cache(80)
def patterns(d, order):
    # Integrate over independent kick scales and uniformly distributed depths.
    if order == 1:
        j, w = np.indices((d, len(WIDTHS))).reshape(2, -1)
        return j[:, None], np.asarray(WIDTHS)[w, None]
    a, b = np.triu_indices(d, 2)
    u, v, w = np.indices((len(a), len(WIDTHS), len(WIDTHS))).reshape(3, -1)
    return np.column_stack((a[u], b[u])), np.asarray(WIDTHS)[np.column_stack((v, w))]


def marginal(mean, cov, scale, indices, sigmas):
    """Integrate extra angular variance, accounting for joint posterior covariance."""
    col = (4 + indices[:, :, None] * 2 + np.arange(2)).reshape(len(indices), -1)
    w = sigmas.repeat(2, axis=1) / scale[col]
    ident = np.eye(w.shape[1])
    U = ident + (ident - cov[col[:, :, None], col[:, None, :]]) * w[:, None, :] * w[:, :, None]
    b = w * mean[col]
    invb = np.linalg.solve(U, b[:, :, None])[:, :, 0]
    det = 2.0 * np.log(np.linalg.cholesky(U).diagonal(axis1=1, axis2=2)).sum(1)
    assert np.isfinite(det).all()
    vals = 0.5 * (np.einsum("ij,ij->i", b, invb) - det)
    return vals, col, invb * w


def scan(g, b, beam, L, R, *, nullonly=False, investigate=None, frame=None):
    q = g["charges"]
    ids = g["pmt_ids"]
    base = g["fractions"][:, b]
    pos, norm, rev, *_ = water(beam)
    n = len(pos)
    i = rev[ids]
    if frame is not None:
        x0, U = frame
        pos = (pos + PORT - x0) @ U
        norm = norm @ U

    def pool(x):
        return np.bincount(i, weights=x, minlength=n)

    Y = pool(q * base) / GAIN
    M = Y.sum()
    if M < 25 or L < 10 or R < L or len(np.unique(ids[base > 1.0e-10])) < 30:
        return
    # Conditional on the measured beam assignment. Test the absolute yield
    # separately to prevent small charge mismatches setting the opening.
    ran, var, theta = optics(beam)
    d = max(5, min(21, int(np.ceil(L / 5.0))))
    k = 2 * d * int(np.ceil(L / (5.0 * d)))
    ds = L / k
    t = (np.arange(k)[:, None] + 0.5) * ds
    x, y, z = pos.T
    rho = np.maximum(1.0e-8, np.hypot(x, y))
    az = np.c_[x / rho, y / rho]
    v = z - t
    D2 = np.maximum(0.01, v * v + rho * rho)
    D = np.sqrt(D2)
    a = v / D2
    th = np.interp(R - t, ran, theta)
    scatter = np.interp(R, ran, var) - np.interp(R - np.arange(d + 1) * L / d, ran, var)
    vs = np.maximum(np.diff(scatter), 1.0e-10)
    time = (np.arange(d) + 0.5) * L / d
    A = np.c_[np.zeros(k), np.ones(k), t >= time]
    B = np.c_[np.ones(k), t, np.maximum(t - time, 0.0)]
    sc = np.r_[np.repeat(np.r_[3.0, 0.030, np.sqrt(vs)], 2), 0.012, 0.018]
    C = np.c_[np.ones(k), t / L - 0.5]
    eye = np.eye(len(sc))
    V = 0.020**2 + (1.925**2 + 2.0**2) / D2 + 0.25 * vs[np.minimum((t * d / L).astype(int), d - 1)]
    iv = 1.0 / V
    delta = np.arctan2(rho, v) - th
    inc = -(v * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1]) / D
    flux = ds * COEF * cap(inc) * np.sin(th) * np.sqrt(iv) / ((2.0 * np.pi) ** 1.5 * (D2 + 100.0))
    levels = np.array([0.01, 0.025, 0.05, 0.10, 0.20, 0.35, 0.50])

    def field(h, scale):
        u = h * scale
        beta = u[:-2].reshape(-1, 2)
        gap = delta - (A @ beta) @ az.T - a * ((B @ beta) @ az.T) - (C @ u[-2:])[:, None]
        F = flux * np.exp(-0.5 * gap * gap * iv)
        intensity = max(1.0e-20, F.sum())
        F /= intensity
        P = (1.0 - levels[:, None]) * F.sum(0) + levels[:, None] / n
        val = np.log(P) @ Y / DSP
        j = int(val.argmax())
        return float(val[j] - 0.5 * h @ h), P[j], F, gap, levels[j], intensity

    def curvature(h, scale, value):
        _, p, F, gap, diff, E = value
        U = F * gap * iv * (1.0 - diff)
        S = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((S.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.T @ C)) * scale
        J -= F.sum(0)[:, None] * J.sum(0)
        H = eye + (J.T * (M / DSP / p)) @ J
        return H, J.T @ (Y / p) / DSP - h

    def optimize(h, scale, iters):
        val = field(h, scale)
        for _ in range(iters):
            H, G = curvature(h, scale, val)
            step = np.linalg.solve(H, G)
            if G @ step < 0.02:
                break
            for f in (1.0, 0.5, 0.25, 0.125):
                now = h + f * step
                if np.linalg.norm(now[2:4] * scale[2:4]) > 0.18:
                    continue
                other = field(now, scale)
                if other[0] > val[0]:
                    h, val = now, other
                    break
            else:
                break
        H, G = curvature(h, scale, val)
        return h, val, H, G, float(val[0] - np.log(np.diag(np.linalg.cholesky(H))).sum())

    h0, v0, H0, g0, l0 = optimize(np.zeros(len(sc)), sc, 10)
    root = dict(
        length=float(L),
        rg=float(R),
        beam_light=M,
        score=l0,
        expected=v0[-1],
        ambient=v0[4],
        correction=float(h0[-2] * sc[-2] - 0.5 * h0[-1] * sc[-1]),
        slope=float(h0[-1] * sc[-1]),
    )
    if nullonly:
        return root
    if investigate is not None:
        return investigate(**locals())
    cov = np.linalg.inv(H0)
    mean = h0 + cov @ g0

    # Joint evidence in a local Gaussian expansion. Refine the posterior mode
    # at each of the leading distinct depths with all path parameters free.
    def propose(order):
        ind, sd = patterns(d, order)
        val, col, weights = marginal(mean, cov, sc, ind, sd)
        proposals = []
        for rank in np.argsort(-val):
            jj = ind[rank]

            if any(np.max(abs(jj - prev[1])) <= 1 for prev in proposals):
                continue
            vv = col[rank]
            new = sc.copy()
            new[vv] = np.hypot(sc[vv], sd[rank].repeat(2))
            h = (mean + cov[:, vv] @ weights[rank]) * sc / new
            proposals.append((int(rank), jj, new, h))
            if len(proposals) >= 2:
                break
        return val, ind, sd, proposals

    offers = [propose(k) for k in (1, 2)]
    lbf = np.array([logsumexp(a) - np.log(len(a)) for a, *_ in offers])
    root.update(linear_one=lbf[0], linear_two=lbf[1])
    if lbf.max() < -3.0:
        return root, None

    def model(order, offer):
        val, ind, sd, proposals = offer
        # Replace the dominant integrated mode by its nonlinear correction.
        reference = logsumexp(val) - np.log(len(val))
        solutions = []
        for rank, jj, new, h in proposals:
            h, post, H, grad, ell = optimize(h, new, 8)
            solutions.append((float(ell - l0), rank, jj, new, h, post, H))
        gain, rank, jj, new, h, post, H = max(solutions, key=lambda v: v[0])
        # Use the integrated-to-peak ratio from the same local expansion.
        bf = gain + (reference - val.max())
        raw, p, F, gap, diff, mu = post
        dy = (h[:-2] * new[:-2]).reshape(-1, 2)
        splits = np.searchsorted(t[:, 0], time[jj])
        arms = np.stack([m.sum(0) for m in np.split(F, splits, axis=0)])
        mu0 = arms.sum(1)
        arms = (1.0 - diff) * arms + diff * mu0[:, None] / n
        shares = base[:, None] * arms[:, i].T / p[i, None]
        assert np.allclose(shares.sum(1), base, atol=1.0e-9)

        def support(y):
            return min(
                len(np.unique(ids[y > 1.0e-10])),
                float(np.minimum(1.0, pool(y * np.maximum(1.0, q))).sum()),
            )

        sup = np.array([support(y) for y in shares.T])
        Q = q @ shares / GAIN
        e = mu0 * mu
        pull = (Q * (1.0 - diff) - 0.8 * e) / np.sqrt(1.0 + 0.8 * e * DSP)
        jumps = []
        for j in jj:
            depth = float(time[j])
            focal = (
                np.r_[dy[0] + dy[1] * depth + np.maximum(0.0, depth - time) @ dy[2:], depth] + PORT
            )
            u0 = dy[1 : j + 2].sum(0)
            u1 = u0 + dy[j + 2]
            opening = (
                np.interp(R - depth, ran, theta)
                + h[-2] * new[-2]
                + (depth / L - 0.5) * h[-1] * new[-1]
            )
            if (
                min(opening, np.arccos(1.0 / 1.344) - opening) < 0
                or max(np.linalg.norm(u0), np.linalg.norm(u1)) > 0.35
            ):
                return
            try:
                geo = assess(
                    focal,
                    np.r_[u0, 1.0],
                    np.r_[u1, 1.0],
                    np.degrees(opening),
                    np.degrees(opening),
                    disks=False,
                )
            except ValueError as ex:
                if "Outside" in str(ex):
                    return
                raise
            jumps.append(
                dict(
                    depth=depth,
                    xyz=focal.tolist(),
                    incoming=np.r_[u0, 1.0].tolist(),
                    outgoing=np.r_[u1, 1.0].tolist(),
                    pitch=geo["score"],
                    turn=geo["angle_deg"],
                    opening=float(np.degrees(opening)),
                    wall=geo["L_in_cm"],
                )
            )
        z = np.log(p / v0[1])[i]
        common = q * base * z / (GAIN * DSP)
        module = np.bincount(ids // 100, weights=common)
        w = np.minimum(2.0, q) * base
        # Test whether the gain survives dropping the strongest module, and
        # whether other measured activity makes the candidate redundant.
        rawhits = pool(q) / GAIN
        from ..views.network_view import neighbors

        bed = (
            0.9 * (neighbors(beam) @ np.maximum(0.0, rawhits - Y))
            + 0.1 * np.maximum(0.0, rawhits - Y).mean()
            + 0.001
        )
        whole = rawhits @ np.log((M * p + bed) / (M * v0[1] + bed)) / DSP
        note = dict(
            bf=float(bf),
            gain=gain,
            linear=val[rank],
            scale=sd[rank].tolist(),
            jumps=jumps,
            sites=sup.tolist(),
            observed=Q.tolist(),
            expected=e.tolist(),
            minpull=float(pull.min()),
            capped=float(w @ z),
            independent=float(common.sum() - module.max()),
            whole=float(whole),
            order=order,
            early=float(time[jj[0]]),
            light=mu,
        )
        return note, shares

    results = [model(o, m) for o, m in enumerate(offers, 1)]
    candidates = []
    parts = []
    for j, res in enumerate(results):
        if not res:
            continue
        note, p = res
        note["start"] = len(parts)
        parts.extend(p.T[:-1])
        candidates.append(note)
    if not candidates:
        return root, None
    root["fits"] = candidates
    return root, np.column_stack(parts)


def measure(Z, beam, times, *, investigate=None):
    if beam not in ("pion", "proton"):
        return
    g = Z["groups"]
    b = Z["beam_column"]
    if not b:
        return
    ids = g["pmt_ids"]
    q = g["charges"]
    F = g["fractions"]
    if len(np.unique(ids[F[:, b] > 1.0e-10])) < 30:
        return
    sol = profile(ids, q, F[:, [0, b]], beam)
    if not sol:
        return
    L, R = sol[1][0], sol[2][0]
    grid = optics(beam)
    ran = water(beam)
    pad = np.interp(ran[-1][0], grid[2], grid[0])
    # Profile a small set of neighbouring lengths and ranges under the
    # smooth path before testing extra scattering points.
    R = R + pad
    rough = scan(g, b, beam, L, R, nullonly=True)
    if not rough:
        return
    top = rough
    for l in (L - max(4.0, L / 12.0), min(288.0, L + max(4.0, L / 12.0)), min(288.0, R)):
        if abs(l - L) < 1.0 or abs(l - L) > max(15.0, L / 8.0) or l > R:
            continue
        choice = scan(g, b, beam, l, R, nullonly=True)
        if choice and choice["score"] > top["score"]:
            top = choice
    ell = top["length"]
    angle = np.interp(R, grid[0], grid[2])
    for dt in (top["correction"], -0.015, 0.015):
        r = float(np.interp(angle + dt, grid[2], grid[0]))
        if r < ell or abs(r - R) < 1.0:
            continue
        choice = scan(g, b, beam, ell, r, nullonly=True)
        if choice and choice["score"] > top["score"]:
            top = choice
    root, x = scan(g, b, beam, top["length"], top["rg"], investigate=investigate)
    root.update(
        previous=bool(Z.get("first_vertex")),
        endpoint=bool(Z.get("candidate")),
        original=L,
        start_range=R,
    )
    return root, x
