"""A pion at rest predicts a late lower envelope for secondary arrival
times. Check unassigned pulses on PMTs outside the forward cone and at
large angles to the most distal beam. A photon from a conversion can
travel at c for part of its path before producing optical light.
"""

from ..decay.pion_stop import table, water, unit, profile, median, sky, N, H, C, G, M, PORT, fit, np
from scipy.special import logsumexp


def horizon(pos, source, axis):
    m = 105.6583755
    pstar = (M * M - m * m) / (2.0 * M)
    maxmu = np.arcsin(pstar / (m / np.sqrt(1.344**2 - 1.0)))
    cone = np.arccos(1.0 / 1.344)
    d = pos - source
    dist = np.maximum(0.1, np.linalg.norm(d, axis=1))
    return (
        np.arccos(np.clip((d @ axis) / dist, -1.0, 1.0))
        - cone
        - maxmu
        - 2.0 * np.hypot(0.03, 3.85 / dist)
    )


def test(g, b, times, independent, X):
    ids = g["pmt_ids"]
    q = g["charges"]
    F = g["fractions"]
    w = np.minimum(2.0, q)
    if not b or w @ F[:, b] < 15:
        return
    B = F[:, b]
    S, A, U, V, t1, t2 = X.T
    pre = np.maximum(S / A, U / V)
    free = np.clip((1.0 - B) * (1.0 - pre), 0.0, 1.0)
    if w @ free < 15.0:
        return
    anchor = w * B * np.minimum(S / A, U / V) * (t1 > 0.0) * (t2 > 0.0)
    if anchor.sum() < 15.0:
        return
    p, norm, rev, *_ = water("pion")
    pos = p[rev[ids]]
    obs = np.asarray(times)[g["input_indices"]].astype(float)
    t0 = median(obs - 0.5 * (t1 + t2), anchor)
    t = obs - t0
    tts2 = (1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355**2
    spread = median(np.abs(t - 0.5 * (t1 + t2)), anchor) / 0.67448975
    floor = np.clip(spread**2 - median(tts2, anchor), 0.0, 1.0)
    err = np.sqrt(0.55**2 + tts2 + floor)
    # A long muon from pion decay typically leaves forward light from
    # the parent and daughter. Test the available side-facing PMTs.
    r, T, E, pad = table()
    full = independent["full"]
    cut = independent["cut"]
    a, ll, rr = profile(ids, q, F[:, [0, b]], "pion")
    L = ll[0]
    rp = rr[0] + pad
    rg = full["rg"]
    front = np.array(full["xyz"]) - PORT
    v = np.r_[full["pos"], 0.0]
    axis = unit(front - v)
    tail = unit(full["tangent"])
    stop = front - r[0] * tail
    points = [stop, v + axis * (rp - r[0]), np.array(cut["xyz"]) - PORT, v + axis * L]
    delays = [
        np.interp(rg, r, T),
        np.interp(rp, r, T),
        np.interp(cut["rg"], r, T) - np.interp(cut["rg"] - cut["length"], r, T),
        np.interp(rp, r, T) - np.interp(rp - L, r, T),
    ]
    prior = np.linspace(0.05, 1.0, 20) * min(full["length"], rg, rp)
    for depth in prior:
        points.append(v + depth * axis)
        delays.append(np.interp(rg, r, T) - np.interp(rg - depth, r, T))
    origins = np.array(points)
    delay = np.array(delays)
    ok = ((origins + PORT) @ N.T <= H + 0.01).all(1)
    if not ok[:2].any() or not ok[2:].any():
        return
    delta, dist = sky(pos, t, origins, delay)
    stop_distance = (origins[:2] - v) @ axis
    depth = (origins - v) @ axis
    valid = ok & (depth < stop_distance[ok[:2]].min()) & (delay < delay[:2][ok[:2]].min())
    valid[:2] = False
    if not valid.any():
        return

    def trim(light):
        a = np.minimum(1.0, np.bincount(ids, weights=light))
        return a.sum()

    angle = horizon(pos, v, axis)
    later = horizon(pos, v + axis * 0.5 * min(rp, rg), axis)
    extended = horizon(pos, v + axis * min(L, full["length"]), tail)
    label = np.unique(ids // 100, return_inverse=True)[1].ravel()
    fold = (np.unique(ids // 100)[label] % 2).astype(bool)

    def group(mask):
        votes = w * free * mask
        active = votes > 1.0e-10
        cnt = trim(votes)
        if cnt < 8.0 or votes.sum() < 8.0:
            return

        weights = votes[active]
        sig = err[active]
        z = delta[:, active]
        D = dist[:, active]
        mods = label[active]
        odd = fold[active]
        # Fastest possible propagation assuming a point source at the
        # earlier fitted stop. This is conditional on beam clock and range.
        fastest = (z[:2] + (G - 1.0 / C) * D[:2])[ok[:2]].max(0)
        observed = z[:2][ok[:2]].max(0)
        tedge = median(fastest, weights)
        light = q @ (free * mask)
        out = dict(
            area=cnt,
            weight=votes.sum(),
            charge=light,
            share=light / q.sum(),
            late=median(observed, weights),
            causal=tedge,
            nmod=len(np.unique(mods)),
            cm=depth[:2].min(),
            sumq=q.sum(),
        )
        # Approximate the possible gamma flight correction by a mixture
        # of path lengths up to the receiver. The same normalized mixture
        # and the same unassociated prompt component apply to each source.
        for name, advance in [("point", False), ("flight", True)]:
            offsets = np.linspace(-1.0, 1.0, 9)
            models = []
            for dt in offsets:

                def prob(res):
                    return np.exp(-0.5 * ((res - dt) / sig) ** 2) / (np.sqrt(2.0 * np.pi) * sig)

                p = prob(z)
                if advance:
                    p = (
                        0.25 * p
                        + 0.5 * prob(z + (G - 1.0 / C) * np.minimum(25.0, D))
                        + 0.25 * prob(z + (G - 1.0 / C) * np.minimum(70.0, D))
                    )
                models.append(np.log(0.80 * p + 0.20 / 15.0))
            field = np.stack(models)
            prior = -0.5 * (offsets / 0.35) ** 2

            def evidence(w):
                m = field @ w + prior[:, None]
                j = m.argmax(0)
                score = logsumexp(m, axis=0) - logsumexp(prior)
                score[~ok] = -1.0e12
                h = score[:2].argmax()
                k = np.argmax(np.where(valid, score, -np.inf))
                return h, k, field[j[k], k] - field[j[h], h], score

            h, k, diff, scores = evidence(weights)
            improvement = scores[k] - scores[h]
            factor = logsumexp(scores[valid]) - np.log(valid.sum()) - scores[h]
            held = improvement - np.bincount(mods, weights=diff * weights).max()
            checks = []
            locations = []
            for use in (odd, ~odd):
                hh, kk, dd, ss = evidence(weights * use)
                checks.append(float(dd @ (weights * (~use))))
                locations.append(depth[kk])
            out[name] = dict(
                depth=depth[k],
                advance=delay[h] - delay[k],
                gain=improvement,
                score=factor,
                held=held,
                cv=sum(checks),
                block=min(checks),
                difference=abs(locations[1] - locations[0]),
                strength=scores[k] + np.log(15.0) * weights.sum(),
            )
        return out

    tests = {}
    for name, s in [
        ("side", angle > 0.0),
        ("half", later > 0.0),
        ("end", extended > 0.0),
        ("all", free > 0.0),
    ]:
        a = group(s)
        if a:
            tests[name] = a
    return dict(
        views=tests,
        range_full=rg,
        range_alt=rp,
        through=full["length"] < rg - 1.0,
        clock=t0,
        base=w @ B,
        sigma=spread,
    ), None


def measure(Z, beam, times):
    if beam != "pion" or not Z["beam_column"]:
        return
    v = fit(Z, beam, times)
    if not v:
        return
    return test(Z["groups"], Z["beam_column"], times, *v)
