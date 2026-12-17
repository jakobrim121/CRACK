"""Can a single slowing beam illuminate both candidate groups?
Test local impulse and energy-loss alternatives against a continuous beam.
The extra opening step is restricted to a loss. All calculated optical
shares and evidence are independent of simulated histories and settings.
"""

import numpy as np
from scipy.special import log_ndtr, logsumexp
from ..tracks.ordered_scatter import measure as profile, DSP, GAIN, scan
from .unbroken import grids


def log_odds(K, g, s, loss):
    # K and g are the local precision and score after marginalizing the
    # familiar entry, velocity and scattering nuisance parameters.
    A = np.eye(len(s)) + K * s[:, None] * s[None, :]
    P = np.linalg.inv(A)
    b = s * g
    m = P @ b
    t = 0.5 * (m @ b - np.linalg.slogdet(A)[1])
    if loss:
        t += np.log(2.0) + log_ndtr(m[-1] / np.sqrt(P[-1, -1]))
    return t, m * s


def evaluate(
    *,
    h0,
    H0,
    g0,
    v0,
    sc,
    n,
    A,
    B,
    C,
    az,
    iv,
    a,
    t,
    L,
    R,
    theta,
    ran,
    time,
    Y,
    d,
    base,
    q,
    ids,
    i,
    beam,
    M,
    root,
    **rest,
):
    value, p, F, gap, diff, flux = v0
    U = F * gap * iv * (1.0 - diff)
    S = A.T @ U + B.T @ (U * a)
    J = np.column_stack(((S.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.T @ C)) * sc
    f = F.sum(0)
    J -= f[:, None] * J.sum(0)
    wt = M / DSP / p
    score = Y / p / DSP
    assert np.max(abs(np.eye(len(sc)) + (J.T * wt) @ J - H0)) < 1.0e-5
    assert np.max(abs(J.T @ score - h0 - g0)) < 1.0e-5
    # Extra impulse response is already present in J. Add a step decrease
    # in cone angle from the same depth. For small losses its derivative
    # grows as the particle slows. Bound it to the local linear regime.

    deriv = np.gradient(theta, ran)
    index = np.searchsorted(t[:, 0], time)
    mask = t >= time
    z = np.interp(R - t[:, 0], ran, deriv)[:, None] / np.maximum(
        1.0e-10, np.interp(R - time, ran, deriv)
    )
    edge = -U.T @ (mask * np.clip(z, 0.25, 3.0))
    edge -= f[:, None] * edge.sum(0)
    W = np.column_stack([J, edge])
    H = (W.T * wt) @ W
    cov = np.linalg.inv(H0)
    Z = H[: len(sc)]
    K = H - Z.T @ cov @ Z
    gradient = W.T @ score - Z.T @ (cov @ g0)

    pieces = (1.0 - diff) * F[:, i] + diff * F.sum(1)[:, None] / n
    frac = np.cumsum(pieces, axis=0)[index - 1] / p[i]
    frac = np.clip(frac, 0.0, 1.0)
    obs = frac @ (q * base / GAIN)
    total = F.sum(1).cumsum()[index - 1] * flux
    mass = {"pion": 139.57039, "proton": 938.27208816}[beam]
    records = []
    weight = []
    for ix in range(d):
        j = 4 + ix * 2
        js = np.array([j, j + 1, len(sc) + ix])
        scale = np.array([sc[j], sc[j + 1], 1.0])
        A0 = K[np.ix_(js, js)] / np.outer(scale, scale)
        b0 = gradient[js] / scale
        op = np.interp(R - time[ix], ran, theta)
        beta = np.clip(1.0 / (1.344 * np.cos(op)), 0.01, 0.99999)
        momentum = mass * beta / np.sqrt(1.0 - beta * beta)
        height = np.clip(70.0 / momentum, 0.025, 0.15)
        q1, u1 = log_odds(A0[:2, :2], b0[:2], np.full(2, height), False)
        q2, u2 = log_odds(A0, b0, np.r_[height, height, min(op / 3.0, 0.045)], True)
        q3, u3 = log_odds(A0[-1:, -1:], b0[-1:], np.r_[min(op / 3.0, 0.045)], True)
        joint = np.logaddexp(q1, q2) - np.log(2.0)
        pull = abs(obs[ix] - total[ix] * M / flux) / np.sqrt(
            1.0 + DSP * M * total[ix] / flux * (1.0 - total[ix] / flux)
        )
        R0 = np.array([obs[ix], max(0.0, M - obs[ix])])
        R1 = np.array([total[ix], max(0.0, flux - total[ix])])
        prop = np.min((R0 * (1.0 - diff) - 0.80 * R1) / np.sqrt(1.0 + 0.80 * R1 * DSP))
        records.append(
            dict(
                depth=time[ix],
                opening=np.degrees(op),
                turn=np.degrees(np.linalg.norm(u2[:2])),
                loss=np.degrees(u2[-1]),
                impulse=q1,
                drop=q3,
                combined=q2,
                mixture=joint,
                pull=pull,
                weak=prop,
                light=total[ix],
                claimed=obs[ix],
                kink=np.linalg.norm(h0[j : j + 2]),
                scale=height,
            )
        )
        weight.append(joint)
    terms = np.asarray(weight)
    arms = base[:, None] * frac.T
    root.update(
        changes=records,
        global_bf=logsumexp(terms) - np.log(d),
        maximum=terms.max(),
        steps=d,
        penalty=h0 @ h0,
        impulse=logsumexp([z["impulse"] for z in records]) - np.log(d),
        drop=logsumexp([z["drop"] for z in records]) - np.log(d),
        combined=logsumexp([z["combined"] for z in records]) - np.log(d),
        slow=R - L,
    )
    return root, arms


def smooth(beam, ids, q, first, other):
    w = np.minimum(2.0, q)
    B = first + other
    if w @ B < 30.0 or min(w @ first, w @ other) < 8.0:
        return
    g = dict(charges=q, pmt_ids=ids, fractions=np.column_stack([1.0 - B, B]))
    opt = profile(dict(groups=g, beam_column=1), beam, None, investigate=evaluate)
    if not opt:
        return
    s, a = opt
    r = review(s, a, w, B, first, other)
    if r["shape"] < 0.50:
        return r
    D, e, rg, l, whole, rev, wall = grids(beam)
    Y = np.bincount(rev[ids], weights=q * B / GAIN, minlength=D.shape[1])
    dots = D @ np.sqrt(Y).astype(np.float32)
    amplitude = np.clip(dots / np.maximum(1.0e-6, e), np.sqrt(0.8), np.sqrt(1.2))
    idx = np.argmax(2.0 * dots * amplitude - e * amplitude**2)
    r.update(
        seed=l[idx],
        seedR=rg[idx],
        affinity=float(dots[idx] / np.sqrt(max(1.0e-7, Y.sum() * e[idx]))),
    )
    otherfit = scan(g, 1, beam, l[idx], rg[idx], investigate=evaluate)
    if otherfit:
        h = review(*otherfit, w, B, first, other)
        r.update(absolute=h)
    return r


def review(s, a, w, B, first, other):
    def dice(t, V):
        return 2.0 * (w @ np.minimum(V, t[:, None])) / np.maximum(0.01, w @ t + w @ V)

    da = dice(first, a)
    db = dice(other, B[:, None] - a)
    minD = np.minimum(da, db)
    h = int(np.argmax(minD))
    rows = s.pop("changes")
    local = rows[h]
    near = [t for t in rows if abs(t["depth"] - local["depth"]) <= 7.9883]
    norm = s["expected"]
    Q = s["beam_light"]
    signal = Q * (1.0 - s["ambient"])
    gain = signal / max(0.001, norm)
    r = dict(s)
    r.update(
        shape=minD[h],
        left=da[h],
        right=db[h],
        local=logsumexp([z["mixture"] for z in near]) - np.log(len(near)),
        corner=max(z["mixture"] for z in near),
        rate=gain,
        excess=(signal - 1.2 * norm) / np.sqrt(1.0 + 1.2 * norm * DSP),
        deficit=(0.8 * norm - signal) / np.sqrt(1.0 + 0.8 * norm * DSP),
        cost=s["penalty"] / (2 * s["steps"] + 6),
    )
    r.update({"at_" + k: v for k, v in local.items()})
    return r


def measure(Z, beam, times, F, b, previous):
    if beam == "muon" or not b or F.shape[1] <= 2:
        return
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    rows = []
    for j in range(1, F.shape[1]):
        if b == j:
            continue
        trial = smooth(beam, ids, q, F[:, b], F[:, j])
        if trial:
            rows.append(dict(trial, j=j))
    if rows:
        return dict(tag=b, rows=rows), None
