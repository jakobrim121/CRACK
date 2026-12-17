"""Rate and direction model for a slowing secondary in a bounded vessel.
Conditional path integral for multiple Coulomb scattering and one hard kick.
No event metadata. Depth and the water stopping range come from the tagged light.
The inference is a small-angle approximation, without learned parameters.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.special import logsumexp
from ..beam.beam_kink import water
from ..views.radiance_view import PORT
from ..ring_geometry import assess


def fit_at(W, beam, extent, report, frame):
    b = W["beam_column"]
    g = W["groups"]
    F = g["fractions"]
    if beam not in ("pion", "proton") or not b:
        return
    ids = g["pmt_ids"]
    q = g["charges"]
    base = F[:, b]
    ww = np.minimum(2.0, q) * base
    # Each arm must have separate support. Disregard the incident column if
    # even its total number of distinct illuminated sites cannot support two.
    if len(np.unique(ids[base > 1.0e-10])) < 30:
        return
    pos, norm, rev, ran, var, theta = water(beam)
    origin0, frameU = frame
    pos = (pos + PORT - origin0) @ frameU
    norm = norm @ frameU
    L, R = extent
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
    cap = pool(ww)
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
    from ..views.radiance_view import cap as angular, COEF
    from ..ring_geometry import towall_cm

    # Model the pressure on total yield together with angular shape.
    # m and the total rate use the same single-PE dispersion.
    dispersion = 1.0 + 1.0 / 5.113466869
    inc = -(v * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1]) / D
    flux = (
        COEF
        * ds
        * angular(inc)
        * np.sin(th)
        * np.sqrt(iv)
        / ((2.0 * np.pi) ** 1.5 * (D2 + 100.0) * dispersion)
    )
    extent = float(towall_cm(origin0, frameU[:, 2])[0])
    # One central tube spacing at the candidate interaction depth. Keep
    # a floor for angular blur and a cap for the small-slope expansion.
    widths = np.clip(np.arctan2(7.9883, np.maximum(0.0, extent - time)), 0.020, 0.14)
    levels = np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5])

    def field(h, st):
        beta = (h[:-2] * st[:-2]).reshape(-1, 2)
        turn = (A @ beta) @ az.T
        translation = (B @ beta) @ az.T
        gap = delta - turn - a * translation - (C @ (h[-2:] * st[-2]))[:, None]
        light = flux * np.exp(-0.5 * gap**2 * iv)
        amount = max(1.0e-24, light.sum())
        light /= amount
        p = light.sum(0)
        probs = p[None, :] + levels[:, None] * (1.0 / n - p)
        scores = np.log(probs) @ counts
        mu = amount / (1.0 - levels)
        amp = np.clip(m / mu, 0.80, 1.20)
        emu = amp * mu
        scores += m * np.log(emu / m) + m - emu
        j = int(np.argmax(scores))
        return float(scores[j] - 0.5 * h @ h), probs[j], light, levels[j], gap, emu[j]

    def fisher(h, st, value):
        _, p, light, frac, gap, emu = value
        U = (1.0 - frac) * light * iv * gap
        spatial = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((spatial.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.T @ C))
        J *= st
        u = J.sum(0)
        J -= light.sum(0)[:, None] * u
        H = eye + (J.T * (m / p)) @ J
        grad = J.T @ (counts / p) - h
        if abs(emu - m) > 1.0e-8:
            deriv = u / (1.0 - frac)
            H += emu * np.outer(deriv, deriv)
            grad += (m - emu) * deriv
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
    report.update(
        null=float(zero[0] - 0.5 * np.linalg.slogdet(H0)[1]),
        opening=float((h0[-2] - 0.75 * h0[-1]) * 0.020),
        length=L,
        water=R,
    )
    # Rank-one per transverse coordinate variance inflation. Integrate
    # over all other scattering increments in the local Gaussian limit.
    cov = np.linalg.inv(H0)
    mean = h0 + cov @ g0
    choices = []
    for j, x0 in enumerate(time):
        if min(x0, L - x0) < 2.0:
            continue
        o = slice(4 + 2 * j, 6 + 2 * j)
        prior = widths[j]
        r = vstep[j] / (vstep[j] + prior**2)
        T = np.eye(2) - (1.0 - r) * cov[o, o]
        if np.linalg.det(T) <= 0.0:
            continue
        shift = np.linalg.solve(T, mean[o])
        logbf = np.log(r) - 0.5 * np.linalg.slogdet(T)[1] + 0.5 * (1.0 - r) * shift @ mean[o]
        trial = mean + (1.0 - r) * cov[:, o] @ shift
        st = scale.copy()
        st[o] /= np.sqrt(r)
        trial[o] *= np.sqrt(r)
        choices.append((float(logbf), j, trial, st))
    if not choices:
        return
    odds = logsumexp([v[0] for v in choices]) - np.log(len(choices))
    leads = []
    for raw, j, trial, st in sorted(choices, key=lambda v: -v[0]):
        if any(abs(j - v[1]) <= 1 for v in leads):
            continue
        h, post, H, _ = opt(trial, st, 7)
        bf = post[0] - zero[0] + 0.5 * (np.linalg.slogdet(H0)[1] - np.linalg.slogdet(H)[1])
        leads.append((float(bf), j, h, st, post, raw))
        if len(leads) >= 2:
            break
    bf, j, h, st, post, raw = max(leads, key=lambda v: v[0])
    # Retain the sum of profiled likelihoods for distinct resolved
    # locations, normalized by all tested depths. Omitted nodes contribute
    # zero, so this is conservative against a split for this fixed path.
    loge = logsumexp([v[0] for v in leads]) - np.log(len(choices))
    if loge < 0.0 and odds < 0.0:
        return
    value, p, light, frac, _, emu = post
    k = nd * j + nd // 2
    depth = float(time[j])
    dxy = (h[:-2] * st[:-2]).reshape(-1, 2)
    v0 = dxy[1 : j + 2].sum(0)
    v1 = v0 + dxy[j + 2]
    if max(np.linalg.norm(v0), np.linalg.norm(v1)) > 0.35:
        return
    xy = dxy[0] + dxy[1] * depth + np.maximum(0.0, depth - time) @ dxy[2:]
    vertex = origin0 + frameU @ np.r_[xy, depth]
    opening = np.interp(R - depth, ran, theta) + st[-2] * h[-2] + st[-1] * h[-1] * (depth / L - 0.5)
    if not 0.0 < opening < np.arccos(1.0 / 1.344):
        return
    try:
        geom = assess(
            vertex,
            frameU @ np.r_[v0, 1.0],
            frameU @ np.r_[v1, 1.0],
            np.degrees(opening),
            np.degrees(opening),
            disks=False,
        )
    except ValueError as e:
        if "Outside" in str(e):
            return
        raise
    first = light[:k].sum(0)
    ratio = np.clip(((1.0 - frac) * first + frac * first.sum() / n) / p, 0.0, 1.0)
    left = base * ratio[i]
    right = base - left

    def support(y):
        return min(
            len(np.unique(ids[y > 1.0e-10])),
            float(np.minimum(1.0, pool(y * np.maximum(1.0, q))).sum()),
        )

    sup = min(support(left), support(right))
    if sup < minimum_pmts():
        return
    delta_ll = cap * np.log(p / zero[1])
    hemisphere = az @ (v1 - v0) > 0.0
    front = delta_ll[hemisphere].sum()
    back = delta_ll[~hemisphere].sum()
    # Independent end and brightness checks on the active measured proposal.
    # The reported F/B likelihood uses field-normalized shape. Check where
    # the observed charge lies relative to an absolute, moving proton path.
    tang = A @ dxy
    axis = np.column_stack((tang, np.ones(len(tang))))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    origin = ds * (np.cumsum(axis, axis=0) - 0.5 * axis) + np.r_[dxy[0], 0.0]
    ray = pos[None, :, :] - origin[:, None, :]
    dist = np.maximum(0.01, np.linalg.norm(ray, axis=2))
    ray /= dist[:, :, None]
    co = np.einsum("kij,kj->ki", ray, axis)
    from ..views.radiance_view import cap as response, COEF, GAIN

    cosinc = -np.einsum("kij,ij->ki", ray, norm)
    ob = th + (C @ (h[-2:] * st[-2]))[:, None]
    signed = np.arccos(np.clip(co, -1.0, 1.0)) - ob
    direct = (
        COEF
        * ds
        * response(cosinc)
        * np.sin(ob)
        * np.exp(-0.5 * signed**2 / V)
        / (np.sqrt(V) * (2.0 * np.pi) ** 1.5 * (dist**2 + 100.0))
    )
    # The density must fall inside the same detector vessel.
    from ..ring_geometry import N, H as height

    inside = bool(np.all((origin @ frameU.T + origin0) @ N.T <= height + 1.0e-5))
    mu = np.array([direct[:k].sum(), direct[k:].sum()])
    obs = np.array([q @ left, q @ right]) * (1.0 - frac) / GAIN
    # Allow optical calibration bounds and approximate compound-Poisson noise.
    pull = (obs - mu) / np.sqrt(1.0 + mu * (1.0 + 1.0 / 5.113466869))
    low = (obs - 0.8 * mu) / np.sqrt(1.0 + 0.8 * mu * (1.0 + 1.0 / 5.113466869))
    high = (obs - 1.2 * mu) / np.sqrt(1.0 + 1.2 * mu * (1.0 + 1.0 / 5.113466869))
    # Longitudinal resolution propagated along either arm at the vertex.
    slope = np.interp(R - depth, ran, np.gradient(theta, ran))
    jac = np.sin(opening) / dist[k] + slope
    mean = np.maximum(direct[k] + direct[k - 1], 1.0e-40)
    resolution = np.sqrt(float((mean @ (V[k] / jac**2)) / mean.sum()))
    # The first / last quadrature midpoint cannot be bracketed by
    # separately estimated tangent intervals on its two sides.
    stats = dict(
        prior=float(widths[j]),
        amplitude_count=emu,
        bracketed=bool(0 < j < d - 1),
        node=int(j),
        intervals=d,
        resolution=resolution,
        optical_margin=float(min(depth, L - depth) / max(0.001, resolution)),
        inside=inside,
        predicted=mu.tolist(),
        direct=obs.tolist(),
        diffuse=float(frac),
        null_mix=float(zero[3]),
        slope=float(slope),
        assumed_angle=float(np.degrees(np.interp(R - depth, ran, theta))),
        pull=pull.tolist(),
        min_pull=float(low.min()),
        max_pull=float(high.max()),
        vtx=vertex.tolist(),
        local_delta=(v1 - v0).tolist(),
        incoming=(frameU @ np.r_[v0, 1.0]).tolist(),
        outgoing=(frameU @ np.r_[v1, 1.0]).tolist(),
        towall=float(geom["L_in_cm"]),
    )
    return left, dict(
        **stats,
        pitch=float(geom["score"]),
        turn=float(geom["angle_deg"]),
        L=L,
        R=R,
        depth=depth,
        front=float(front),
        back=float(back),
        cap=float(front + back),
        odds=float(odds),
        raw=raw,
        evidence=float(loge),
        gain=float(value - zero[0]),
        support=sup,
        angle_deg=float(np.degrees(opening)),
        n=float(cap.sum()),
        multi=bool(W["count"] > 1),
    )


def check(W, beam, estimate, mode, frame):
    b = W["beam_column"]
    g = W["groups"]
    F = g["fractions"]
    if beam not in ("pion", "proton") or not b:
        return
    ids = g["pmt_ids"]
    q = g["charges"]
    base = F[:, b]

    # Each arm must have separate support. Disregard the incident column if
    # even its total number of distinct illuminated sites cannot support two.
    if len(np.unique(ids[base > 1.0e-10])) < 30:
        return
    pos, norm, rev, ran, var, theta = water(beam)
    origin0, frameU = frame
    pos = (pos + PORT - origin0) @ frameU
    norm = norm @ frameU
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
    from ..views.radiance_view import cap as angular, COEF, GAIN
    from ..views.network_view import neighbors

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
    prior = estimate["prior"]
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
    external = np.array(estimate["local_delta"])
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
