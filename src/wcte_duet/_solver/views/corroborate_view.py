"""Independent absolute-light check of a K impulse on the whole observed detector.
The nominal K depth and range are fixed. The smooth and kinked models are
both re-optimized on a mixture of the primary and other measured light.
"""

import numpy as np
from ..beam.beam_kink import water


def check(W, beam, estimate, mode):
    b = W["beam_column"]
    g = W["groups"]
    F = g["fractions"]
    if beam != "proton" or not b or W.get("split"):
        return
    ids = g["pmt_ids"]
    q = g["charges"]
    base = F[:, b]

    # Each arm must have separate support. Disregard the incident column if
    # even its total number of distinct illuminated sites cannot support two.
    if len(np.unique(ids[base > 1.0e-10])) < 30:
        return
    pos, norm, rev, ran, var, theta = water(beam)
    L, R = estimate["L"], estimate["R"]
    if not 12 <= L <= R:
        return
    i = rev[ids]
    n = len(pos)

    def pool(x):
        return np.bincount(i, weights=x, minlength=n)

    # Approximate compound-Poisson dispersion from the detector gain and
    # Gamma response. Keep a separate capped-charge check on proposed arms.
    counts = pool(q * base) / (1.0527089682 * (1 + 1 / 5.113466869))
    m = counts.sum()

    if m < 30.0:
        return
    # Integrate light across the full path. Resolve at most fourteen independent
    # direction increments. Diffusion within the elementary interval is not fit.
    d = max(4, min(14, int(np.ceil(L / 6.0))))
    nd = 2 * max(1, int(np.ceil(L / d / 6.0)))
    K = d * nd
    ds = L / K
    t = (np.arange(K)[:, None] + 0.5) * ds
    x, y, z = pos.T
    rho = np.maximum(0.001, np.hypot(x, y))
    az = np.c_[x / rho, y / rho]
    v = z - t
    D2 = v * v + rho**2
    D = np.sqrt(D2)
    a = v / D2
    th = np.interp(R - t, ran, theta)
    delta = np.arctan2(rho, v) - th
    loss = np.interp(R, ran, var) - np.interp(R - np.arange(d + 1) * L / d, ran, var)
    # Independent angular impulses approximate the integral of water
    # scattering power. Entrance offset and slope have separate priors.
    vstep = np.maximum(np.diff(loss), 1.0e-9)
    sigma = np.sqrt(vstep)
    time = (np.arange(d) + 0.5) * L / d
    f = t >= time
    A = np.c_[np.zeros(K), np.ones(K), f]
    B = np.c_[np.ones(K), t, np.maximum(t - time, 0.0)]
    s = np.r_[4.0, 0.045, sigma]
    # Common opening shift and slope are profiled in either hypothesis.
    C = np.c_[np.ones(K), t / L - 0.5]
    scale = np.r_[np.repeat(s, 2), 0.020, 0.030]
    npar = len(scale)
    eye = np.eye(npar)
    # Optical blur plus unresolved diffusion within a half-step.
    V = 0.020**2 + (1.925**2 + 2.0**2) / D2 + vstep.repeat(nd)[:, None] / 4.0
    iv = 1.0 / V
    from .radiance_view import cap as angular, COEF, GAIN
    from .network_view import neighbors

    inc = -(v * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1]) / D
    flux = (
        COEF * ds * angular(inc) * np.sin(th) * np.sqrt(iv) / ((2.0 * np.pi) ** 1.5 * (D2 + 100.0))
    )
    dispersion = 1 + 1.0 / 5.113466869
    y = pool(q) / GAIN
    direct = pool(q * base) / GAIN
    other = np.maximum(0.0, y - direct)
    capq = pool(q * np.maximum(0.0, 1.0 - base - F[:, 0])) / GAIN
    # Only other PMTs enter the pedestal in the full-detector check.
    if mode == "tag":
        obs = direct
        bed = np.zeros(n)
    elif mode == "free":
        obs = np.maximum(0.0, y - capq)
        bed = np.zeros(n)
    else:
        K = neighbors(beam)
        obs = y
        bed = 0.9 * (K @ other) + (0.1 * other.sum() + 1.0) / n
    frac = np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.50])
    background = bed[None, :] + (frac * direct.sum() / n)[:, None]

    def field(h, st):
        beta = (h[:-2] * st[:-2]).reshape(-1, 2)
        turn = (A @ beta) @ az.T
        translation = (B @ beta) @ az.T
        gap = delta - turn - a * translation - (C @ (h[-2:] * st[-2]))[:, None]
        light = flux * np.exp(-0.5 * gap**2 * iv)
        p = light.sum(0)
        scale0 = np.clip((1.0 - frac) * direct.sum() / max(1.0e-8, p.sum()), 0.8, 1.2)
        # Profile a common calibration amplitude within fixed bounds.
        for _ in range(4):
            prob = scale0[:, None] * p + background
            scale0 = np.clip(scale0 * ((p[None, :] / prob) @ obs) / max(1.0e-8, p.sum()), 0.8, 1.2)
        prob = scale0[:, None] * p + background
        scores = (np.log(prob) @ obs - prob.sum(1)) / dispersion
        j = int(np.argmax(scores))
        return float(scores[j] - 0.5 * h @ h), prob[j], light * scale0[j], frac[j], gap

    def fisher(h, st, value):
        _, p, light, frac0, gap = value
        U = light * iv * gap
        spatial = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((spatial.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.T @ C)) * st
        H = eye + (J.T / (p * dispersion)) @ J
        grad = J.T @ (obs / p - 1.0) / dispersion - h
        return H, grad

    def opt(h, st, iters):
        now = field(h, st)
        for _ in range(iters):
            H, grad = fisher(h, st, now)
            move = np.linalg.solve(H, grad)
            if move @ grad < 0.02:
                break
            for fac in (1.0, 0.5, 0.25, 0.125):
                cand = h + fac * move
                if np.linalg.norm(cand[2:4] * st[2:4]) > 0.18:
                    continue
                nxt = field(cand, st)
                if nxt[0] > now[0]:
                    h, now = cand, nxt
                    break
            else:
                break
        H, g = fisher(h, st, now)
        return h, now, H, g

    h0, zero, H0, g0 = opt(np.zeros(npar), scale, 10)

    j = estimate["node"]
    assert abs(time[j] - estimate["depth"]) < 1.0e-6
    cov = np.linalg.inv(H0)
    mean = h0 + cov @ g0
    prior = 0.12
    o = slice(4 + 2 * j, 6 + 2 * j)
    r = vstep[j] / (vstep[j] + prior**2)
    T = np.eye(2) - (1.0 - r) * cov[o, o]
    shift = np.linalg.solve(T, mean[o])
    trial = mean + (1.0 - r) * cov[:, o] @ shift
    st = scale.copy()
    st[o] /= np.sqrt(r)
    trial[o] *= np.sqrt(r)
    start = h0.copy()
    start[o] *= np.sqrt(r)
    trials = [opt(seed, st, 9) for seed in [trial, start]]
    h, post, H, _ = max(trials, key=lambda p: p[1][0])
    bf = post[0] - zero[0] + 0.5 * (np.linalg.slogdet(H0)[1] - np.linalg.slogdet(H)[1])
    kick = h[o] * st[o]
    external = (np.array(estimate["outgoing"]) - estimate["incoming"])[:2]
    cos = kick @ external / max(1.0e-12, np.linalg.norm(kick) * np.linalg.norm(external))
    ll = (obs * np.log(post[1] / zero[1]) - post[1] + zero[1]) / dispersion
    mod = np.empty(n, int)
    mod[rev[rev >= 0]] = np.flatnonzero(rev >= 0) // 100
    worst = ll.sum() - np.bincount(mod, weights=ll).max()
    return dict(
        bf=float(bf),
        direction=float(cos),
        kick=float(np.linalg.norm(kick)),
        raw=float(ll.sum()),
        independent=float(worst),
    )
