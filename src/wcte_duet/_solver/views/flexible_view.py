"""Conditional path integral for multiple Coulomb scattering and one hard kick.
No event metadata. Depth and the water stopping range come from the tagged light.
The inference is a small-angle approximation, without learned parameters.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.special import logsumexp
from ..beam.beam_kink import water
from ..beam.beam_profile import profile
from ..ring_geometry import assess


def fit_at(W, beam, extent, report):
    b = W["beam_column"]
    g = W["groups"]
    F = g["fractions"]
    if beam != "proton" or not b or W.get("split"):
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
    accept = np.maximum(0.0, -(v * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1])) / D**3
    flux = np.sin(th) * accept * np.sqrt(iv)
    levels = np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5])

    def field(h, st):
        beta = (h[:-2] * st[:-2]).reshape(-1, 2)
        turn = (A @ beta) @ az.T
        translation = (B @ beta) @ az.T
        gap = delta - turn - a * translation - (C @ (h[-2:] * st[-2]))[:, None]
        light = flux * np.exp(-0.5 * gap**2 * iv)
        light /= max(1.0e-24, light.sum())
        p = light.sum(0)
        probs = p[None, :] + levels[:, None] * (1.0 / n - p)
        scores = np.log(probs) @ counts
        j = int(np.argmax(scores))
        return float(scores[j] - 0.5 * h @ h), probs[j], light, levels[j], gap

    def fisher(h, st, value):
        _, p, light, frac, gap = value
        U = (1.0 - frac) * light * iv * gap
        spatial = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((spatial.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.T @ C))
        J *= st
        J -= light.sum(0)[:, None] * J.sum(0)
        H = eye + (J.T * (m / p)) @ J
        grad = J.T @ (counts / p) - h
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
    prior = 0.12
    for j, x0 in enumerate(time):
        if min(x0, L - x0) < 2.0:
            continue
        o = slice(4 + 2 * j, 6 + 2 * j)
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
    loge = bf - np.log(len(choices))
    if loge < 0.0 and odds < 0.0:
        return
    value, p, light, frac, _ = post
    k = nd * j + nd // 2
    depth = float(time[j])
    dxy = (h[:-2] * st[:-2]).reshape(-1, 2)
    v0 = dxy[1 : j + 2].sum(0)
    v1 = v0 + dxy[j + 2]
    if max(np.linalg.norm(v0), np.linalg.norm(v1)) > 0.35:
        return
    xy = dxy[0] + dxy[1] * depth + np.maximum(0.0, depth - time) @ dxy[2:]
    vertex = np.r_[xy, depth] + [0.0, -42.476249695, -134.8763]
    opening = np.interp(R - depth, ran, theta) + st[-2] * h[-2] + st[-1] * h[-1] * (depth / L - 0.5)
    if not 0.0 < opening < np.arccos(1.0 / 1.344):
        return
    try:
        geom = assess(
            vertex,
            np.r_[v0, 1.0],
            np.r_[v1, 1.0],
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
    from .radiance_view import cap as response, COEF, GAIN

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

    inside = bool(np.all((origin + [0.0, -42.476249695, -134.8763]) @ N.T <= height + 1.0e-5))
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
        incoming=np.r_[v0, 1.0].tolist(),
        outgoing=np.r_[v1, 1.0].tolist(),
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


def refine(W, beam):
    from .bracket_view import tests

    if beam != "proton" or not W["beam_column"] or W.get("split"):
        return
    g = W["groups"]
    b = W["beam_column"]
    F = g["fractions"]
    if len(np.unique(g["pmt_ids"][F[:, b] > 1.0e-10])) < 30:
        return
    _, l, r = profile(g["pmt_ids"], g["charges"], F[:, [0, b]], beam)
    L, R = l[0], r[0]
    baseline = {}
    orig = fit_at(W, beam, (L, R), baseline)
    if orig is None:
        return
    v = orig[1]
    trial = [(baseline, orig)]
    seen = {(round(L, 3), round(R, 3))}
    _, _, _, dist, var, theta = water(beam)

    def probe(ell, ran):
        if not 12.0 <= ell <= 288.0:
            return
        ran = min(max(dist), max(ell, ran))
        key = round(ell, 3), round(ran, 3)
        if key in seen:
            return
        seen.add(key)
        note = {}
        f = fit_at(W, beam, (ell, ran), note)
        if note:
            trial.append((note, f))

    # First vary the optical endpoint allowing one and two projected
    # longitudinal resolutions or an independently measured optical endpoint.
    d = np.clip(v["resolution"], 4.0, L / 4.0)
    for step in (-2, -1, 1, 2):
        probe(L + step * d, R)
    D = W["geometry_q"]["mixed"]["original_record"]
    entry = D.get("entry")
    if entry and D.get("physical") == D.get("beam_before"):
        probe(entry["length_cm"], R)
    # Alternate coordinate moves of a water track. Interpret an entrance
    # opening shift through the range table, not as an energy input.
    top = max(trial, key=lambda z: z[0]["null"])[0]
    t0 = np.interp(top["water"], dist, theta)
    ell = top["length"]
    for t in [t0 - 0.020, t0 + 0.020, t0 + top["opening"]]:
        rc = float(np.interp(t, theta, dist))
        probe(ell, rc)
    top = max(trial, key=lambda z: z[0]["null"])[0]
    for step in (-1.0, 1.0):
        probe(top["length"] + 0.5 * step * d, top["water"])
    greatest = max(a["null"] for a, f in trial)
    den = logsumexp([a["null"] for a, f in trial])
    valid = [(a, f) for a, f in trial if f and tests(f[1])["floorF"]]
    origin = tests(v)["floorF"]
    record = dict(
        accepted=origin,
        n=len(trial),
        valid=len(valid),
        nll=greatest - baseline["null"],
        L=L,
        R=R,
        topL=top["length"],
        topR=top["water"],
        ref=v["evidence"],
    )
    if not valid:
        return record, None
    x, selected = max(valid, key=lambda z: z[0]["null"] + z[1][1]["evidence"])
    alt = x["null"] + selected[1]["evidence"] - greatest
    integrated = logsumexp([a["null"] + f[1]["evidence"] for a, f in valid]) - den
    candidates = [(a, f) for a, f in valid if abs(f[1]["depth"] - selected[1]["depth"]) <= d]
    compatible = logsumexp([a["null"] + f[1]["evidence"] for a, f in candidates]) - den
    record.update(
        alt=float(alt),
        integrated=float(integrated),
        compatible=float(compatible),
        chosen=selected[1],
    )
    return record, selected[0]


def rules(v):
    active = bool(v.get("valid", 0))
    z = np.log(19.0)
    fresh = active and v["alt"] > z
    integral = active and v["integrated"] > z
    return dict(
        newK=fresh,
        weightedK=integral,
        localizedK=active and v["compatible"] > z,
        stableK=v["accepted"] and fresh,
        verifiedK=v["accepted"] and integral,
    )
