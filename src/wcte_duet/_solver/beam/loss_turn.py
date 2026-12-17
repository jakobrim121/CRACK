"""Test a simultaneous reduction in Cherenkov opening and change of direction.
Laplace comparison on a slowing beam with random transverse impulses. A speed jump
is a first-order opening step superimposed on the water range curve. Same species.
Uses measured digits, PMT survey and the incident particle type. Units cm and rad.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.special import log_ndtr, logsumexp
from .beam_profile import profile
from .beam_kink import water
from ..views.network_view import neighbors
from ..views.radiance_view import GAIN, PORT, COEF, cap
from ..ring_geometry import N, H, assess


def test(g, b, beam, L, R):
    ids = g["pmt_ids"]
    q = g["charges"]
    base = g["fractions"][:, b]
    if not 12 <= L <= R or len(np.unique(ids[base > 1.0e-10])) < 30:
        return
    pos, norm, rev, ran, var, theta = water(beam)
    i = rev[ids]
    n = len(pos)

    def pool(x):
        return np.bincount(i, weights=x, minlength=n)

    direct = pool(q * base) / GAIN
    power = direct.sum()
    if power < 36:
        return
    # Integrate across occupied and quiet PMTs. Fit a shared light calibration
    # with 10% normal uncertainty on its logarithm, distinct from the diffuse flux.
    d = max(4, min(14, int(np.ceil(L / 6.0))))
    nd = 2 * max(1, int(np.ceil(L / d / 6.0)))
    k = d * nd
    ds = L / k
    t = (np.arange(k)[:, None] + 0.5) * ds
    x, y, z = pos.T
    rho = np.maximum(0.001, np.hypot(x, y))
    az = np.c_[x / rho, y / rho]
    v = z - t
    D2 = v * v + rho**2
    D = np.sqrt(D2)
    a = v / D2
    th = np.interp(R - t, ran, theta)
    view = np.arctan2(rho, v)
    loss = np.interp(R, ran, var) - np.interp(R - np.arange(d + 1) * L / d, ran, var)
    vs = np.maximum(np.diff(loss), 1.0e-9)
    time = (np.arange(d) + 0.5) * L / d
    f = t >= time
    A = np.c_[np.zeros(k), np.ones(k), f]
    B = np.c_[np.ones(k), t, np.maximum(t - time, 0.0)]
    sc = np.r_[np.repeat(np.r_[4.0, 0.045, np.sqrt(vs)], 2), 0.02, 0.03, 0.10, 0.0]
    eye = np.eye(len(sc))
    C = np.c_[np.ones(k), t / L - 0.5, np.zeros(k)]
    width = 0.020**2 + (1.925**2 + 2.0**2) / D2 + vs.repeat(nd)[:, None] / 4.0
    iv = 1.0 / width
    inc = -(v * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1]) / D
    field = COEF * ds * cap(inc) * np.sqrt(iv) / ((2.0 * np.pi) ** 1.5 * (D2 + 100.0))
    dispersion = 1 + 1.0 / 5.113466869
    y = pool(q) / GAIN
    other = np.maximum(0.0, y - direct)
    bed = 0.9 * (neighbors(beam) @ other) + (0.1 * other.sum() + 1) / n
    levels = np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.50])
    floor = bed[None, :] + (levels * power / n)[:, None]
    ceil = np.arccos(1 / 1.344)

    def evaluate(h, scale):
        u = h * scale
        beta = u[:-4].reshape(-1, 2)
        nominal = th + (C @ u[[-4, -3, -1]])[:, None]
        opening = np.clip(nominal, 0.01, ceil)
        gap = view - (A @ beta) @ az.T - a * ((B @ beta) @ az.T) - opening
        power0 = field * np.sin(opening) * np.exp(np.clip(u[-2], -2, 2) - 0.5 * gap**2 * iv)
        rate = power0.sum(0) + floor
        scores = (np.log(rate) @ y - rate.sum(1)) / dispersion
        j = int(np.argmax(scores))
        return float(scores[j] - 0.5 * h @ h), rate[j], power0, levels[j], gap, nominal, opening

    def derivative(h, scale, value, save=False):
        _, p, light, frac, gap, arg, ob = value
        U = light * iv * gap
        spatial = A.T @ U + B.T @ (U * a)
        V = (U + light / np.tan(ob)) * ((arg > 0.01) & (arg < ceil))
        J = (
            np.column_stack(
                (
                    (spatial.T[:, :, None] * az[:, None, :]).reshape(n, -1),
                    V.T @ C[:, :2],
                    light.sum(0),
                    V.T @ C[:, 2],
                )
            )
            * scale
        )
        if save:
            return J, V
        return eye + (J.T / (p * dispersion)) @ J, J.T @ (y / p - 1.0) / dispersion - h

    def optimize(h, scale, iters):
        now = evaluate(h, scale)
        for _ in range(iters):
            M, g0 = derivative(h, scale, now)
            move = np.linalg.solve(M, g0)
            if move @ g0 < 0.02:
                break
            for fac in (1.0, 0.5, 0.25, 0.125):
                test = h + fac * move
                if np.linalg.norm(test[2:4] * scale[2:4]) > 0.18:
                    continue
                nxt = evaluate(test, scale)
                if nxt[0] > now[0]:
                    h, now = test, nxt
                    break
            else:
                break
        M, g0 = derivative(h, scale, now)
        return h, now, M, g0

    h0, zero, M0, g0 = optimize(np.zeros(len(sc)), sc, 9)
    log0 = zero[0] - 0.5 * np.linalg.slogdet(M0)[1]
    ref = dict(null=log0, L=L, R=R)
    # Efficiently rank all discontinuities in the local Gaussian approximation.
    # Widen one transverse impulse and add a half-normal downward opening step.
    J, V = derivative(h0, sc, zero, True)
    sig = 0.060
    delta = -sig * (V.T @ f)
    U = delta / (zero[1] * dispersion)[:, None]
    block = U.T @ J
    rhs = (y / zero[1] - 1.0) @ delta / dispersion
    unit = 1.0 + np.sum(U * delta, axis=0)
    options = []
    for j in range(1, d - 1):
        st = sc.copy()
        sl = slice(4 + 2 * j, 6 + 2 * j)
        st[sl] = np.sqrt(vs[j] + 0.12**2)
        st[-1] = sig
        Dsc = st[:-1] / sc[:-1]
        guess = h0.copy()
        guess[:-1] /= Dsc
        M = eye.copy()
        M[:-1, :-1] += (M0 - eye)[:-1, :-1] * Dsc[:, None] * Dsc
        M[-1, :-1] = M[:-1, -1] = block[j, :-1] * Dsc
        M[-1, -1] = unit[j]
        grad = np.r_[(g0 + h0)[:-1] * Dsc, rhs[j]] - guess
        cov = np.linalg.inv(M)
        trial = guess + cov @ grad
        sign = log_ndtr(trial[-1] / np.sqrt(cov[-1, -1])) + np.log(2.0)
        val = (
            0.5
            * (
                h0 @ h0
                - guess @ guess
                + grad @ (trial - guess)
                - np.linalg.slogdet(M)[1]
                + np.linalg.slogdet(M0)[1]
            )
            + sign
        )
        options.append((float(val), j, trial, st))
    opt = max(options)
    if opt[0] < -2.0:
        return ref, None
    leads = []
    for val, j, trial, st in sorted(options, reverse=True):
        if any(abs(j - z[1]) < 2 for z in leads):
            continue
        C[:, 2] = -f[:, j].astype(float)
        h, post, M, _ = optimize(trial, st, 9)
        err = float(np.sqrt(np.linalg.inv(M)[-1, -1]))
        loglike = (
            post[0]
            - 0.5 * np.linalg.slogdet(M)[1]
            + log_ndtr(h[-1] / err)
            + np.log(2.0)
            - np.log(len(options))
        )
        leads.append((float(loglike), j, h, st, post, err, val))
        if len(leads) == 2:
            break
    log1, j, h, st, post, err, val = max(leads)
    if log1 <= log0:
        return ref, None
    depth = float(time[j])
    mid = nd * j + nd // 2
    u = h * st
    dxy = u[:-4].reshape(-1, 2)
    v0 = dxy[1 : j + 2].sum(0)
    v1 = v0 + dxy[j + 2]
    if max(np.linalg.norm(v0), np.linalg.norm(v1)) > 0.35:
        return ref, None
    xy = dxy[0] + dxy[1] * depth + np.maximum(0.0, depth - time) @ dxy[2:]
    vertex = PORT + np.r_[xy, depth]
    ti = np.interp(R - depth, ran, theta) + u[-4] + u[-3] * (depth / L - 0.5)
    to = ti - u[-1]
    if min(ti, to) < theta[0] - 0.02 or max(ti, to) > ceil + 0.02:
        return ref, None
    ti, to = np.clip([ti, to], theta[0], ceil)
    try:
        geom = assess(
            vertex, np.r_[v0, 1.0], np.r_[v1, 1.0], np.degrees(ti), np.degrees(to), disks=False
        )
    except ValueError as e:
        if "Outside" in str(e):
            return ref, None
        raise
    rate, light, mix = post[1:4]
    part = np.array([light[:mid].sum(0), light[mid:].sum(0)])
    expected = part.sum(1)
    weights = part + mix * power / n * (expected / expected.sum())[:, None]
    r = weights[0] / weights.sum(0)
    front = base * r[i]
    rear = base - front

    def support(qs):
        return min(
            len(np.unique(ids[qs > 1.0e-10])),
            float(np.minimum(1.0, pool(qs * np.maximum(1.0, q))).sum()),
        )

    sup = min(support(front), support(rear))
    if sup < minimum_pmts():
        return ref, None
    observed = np.array([q @ front, q @ rear]) * (1.0 - mix) / GAIN
    pull = (observed - 0.8 * expected) / np.sqrt(1.0 + 0.8 * expected * dispersion)
    bright = (observed - 1.2 * expected) / np.sqrt(1.0 + 1.2 * expected * dispersion)
    ll = (y * np.log(rate / zero[1]) - rate + zero[1]) / dispersion
    mod = np.empty(n, int)
    mod[rev[rev >= 0]] = np.flatnonzero(rev >= 0) // 100
    robust = ll.sum() - np.bincount(mod, weights=ll).max()
    raw = pool(np.minimum(2.0, q) * base)
    local = raw @ np.log(rate / zero[1])
    slope = np.interp(R - depth, ran, np.gradient(theta, ran))
    jac = np.sin(to) / D[mid] + slope
    mean = np.maximum(light[mid] + light[mid - 1], 1.0e-40)
    resolution = np.sqrt(float((mean @ (width[mid] / jac**2)) / mean.sum()))
    # Extra information for pion decay rejection. Max. deflection from
    # the pi -> mu nu two-body decay, at the fitted prestep velocity.
    beta = 1.0 / (1.344 * np.cos(ti))
    pstar = (139.57039**2 - 105.6583755**2) / (2.0 * 139.57039)
    maximum = np.arcsin(min(1.0, pstar * np.sqrt(max(0.0, 1 - beta * beta)) / (105.6583755 * beta)))
    tangent = A @ dxy
    axis = np.column_stack((tangent, np.ones(k)))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    origin = ds * (np.cumsum(axis, axis=0) - 0.5 * axis) + PORT + np.r_[dxy[0], 0.0]
    inside = bool(np.all(origin @ N.T <= H + 1.0e-5))
    row = dict(
        depth=depth,
        vertex=vertex.tolist(),
        incoming=np.r_[v0, 1.0].tolist(),
        outgoing=np.r_[v1, 1.0].tolist(),
        towall=geom["L_in_cm"],
        turn=geom["angle_deg"],
        pitch=geom["score"],
        log1=log1,
        pre=val,
        evidence=log1 - log0,
        opening=np.degrees(ti),
        exit=np.degrees(to),
        loss=np.degrees(ti - to),
        uncertainty=np.degrees(err * sig),
        z=h[-1] / err,
        independent=robust,
        local=local,
        margin=min(depth, L - depth) / max(resolution, 0.001),
        direct=expected.tolist(),
        observed=observed.tolist(),
        pull=pull.min(),
        high=bright.max(),
        support=sup,
        diffuse=mix,
        amp=np.exp(u[-2]),
        inside=inside,
        pion=beam == "pion",
        decay=beam == "pion" and geom["angle_deg"] < np.degrees(maximum),
    )
    return ref, (row, front)


def search(result, beam):
    if beam not in ("proton", "pion") or result["additional_first_turn"]:
        return
    W = result["baseline"]
    b = W["beam_column"]
    g = W["groups"]
    F = g["fractions"]
    if not b or W.get("split"):
        return
    if len(np.unique(g["pmt_ids"][F[:, b] > 1.0e-10])) < 30:
        return
    _, lens, ranges = profile(g["pmt_ids"], g["charges"], F[:, [0, b]], beam)
    L, R = lens[0], ranges[0]
    record = test(g, b, beam, L, R)
    if not record or not record[1]:
        return
    # Re-fit both hypotheses over nuisance length and initial speed.
    trials = [record]
    seen = {(round(L, 3), round(R, 3))}
    _, _, _, ran, var, theta = water(beam)
    t0 = np.interp(R, ran, theta)

    def probe(l, r):
        r = min(ran[-1], max(l, r))
        key = (round(l, 3), round(r, 3))
        if l < 12 or l > 288 or key in seen:
            return
        seen.add(key)
        v = test(g, b, beam, l, r)
        if v:
            trials.append(v)

    for step in (-1, 1):
        probe(L + step * max(4.0, L / 10.0), R)
        probe(L, np.interp(t0 + step * 0.02, theta, ran))
    d = W["geometry_q"]["mixed"]["original_record"]
    entry = d.get("entry")
    if entry and d.get("physical") == d.get("beam_before"):
        probe(entry["length_cm"], R)
    z = max(trials, key=lambda t: t[0]["null"])[0]
    for step in (-1, 1):
        probe(z["L"] + step * max(2.0, z["L"] / 20), z["R"])
    options = [(x, v) for x, v in trials if v]
    good = [
        (x, v)
        for x, v in options
        if v[0]["margin"] >= 1.0 and v[0]["inside"] and v[0]["pull"] >= -2.0
    ]
    x, (note, a) = max(good or options, key=lambda t: t[1][0]["log1"])
    score = note["log1"] - z["null"]
    diff = logsumexp([v[0]["log1"] for _, v in good or options]) - logsumexp(
        [x["null"] for x, v in trials]
    )
    return dict(
        note,
        **x,
        score=score,
        integral=diff,
        number=len(trials),
        choices=len(options),
        valid=len(good),
        previous=bool(result["first_vertex"]),
        grouped=W["count"],
        orig=L,
        water=R,
        bestL=z["L"],
        bestR=z["R"],
    ), a


def choices(v):
    ok = bool(v["valid"]) and v["score"] > np.log(19.0)
    safe = ok and v["independent"] > 0.0 and v["local"] > 0.0
    guard = safe and not v["decay"]
    local = guard and v["pitch"] >= 1.0
    return dict(
        phaseV=ok,
        dualV=safe,
        chargeV=guard,
        physicalV=local,
        integralV=guard and v["integral"] > np.log(19.0),
        downV=guard and v["z"] > 0.0,
        lossV=safe and v["z"] > 2.0,
        stepV=safe and v["loss"] > 0.0 and v["pitch"] >= 1.0,
        strictV=local and v["high"] < 2.0,
        pionV=guard and v["pion"],
        protonV=safe and not v["pion"],
        sameV=local and v["previous"],
        smoothV=guard and not v["previous"],
    )
