"""Predict charge in the other half of the modules from a possible elastic turn.
Choose the folds by survey position. Track length, range and current incident
assignment are shared, so this is conditional prediction, not blind validation.
"""

from ..tracks.ordered_scatter import DSP, PORT, GAIN, measure as initial, assess
from ..tracks.held_track import geometry
from scipy.special import logsumexp
import numpy as np


def splitfit(which, field, h0, sc, az, iv, A, B, C, a, n, Y, d):
    idx = np.where(which)[0]
    y = Y[idx]
    M = y.sum()
    if M < 12.0:
        return

    def state(h, scale):
        _, _, F, gap, _, expect = field(h, scale)
        levels = np.array([0.01, 0.025, 0.05, 0.10, 0.20, 0.35, 0.50])
        p = (1.0 - levels[:, None]) * F.sum(0) + levels[:, None] / n
        pp = p[:, idx]
        q = pp / pp.sum(1)[:, None]
        values = np.log(q) @ y / DSP - 0.5 * h @ h
        j = int(values.argmax())
        return values[j], p[j], q[j], F, gap, levels[j]

    def slope(h, scale, v):
        value, p, q, F, gap, diff = v
        U = F * gap * iv * (1.0 - diff)
        S = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((S.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.T @ C)) * scale
        J -= F.sum(0)[:, None] * J.sum(0)
        J = J[idx] / p[idx, None]
        J -= q @ J
        H = np.eye(len(h)) + (J.T * (M * q / DSP)) @ J
        return H, J.T @ y / DSP - h

    def solve(h, scale, steps):
        v = state(h, scale)
        for _ in range(steps):
            H, g = slope(h, scale, v)
            step = np.linalg.solve(H, g)
            if g @ step < 0.02:
                break
            for f in [1.0, 0.5, 0.25, 0.125]:
                u = h + f * step
                if np.linalg.norm(u[2:4] * scale[2:4]) > 0.18:
                    continue
                s = state(u, scale)
                if s[0] > v[0]:
                    v = s
                    h = u
                    break
            else:
                break
        H, g = slope(h, scale, v)
        return h, v, H, g, v[0] - np.log(np.diag(np.linalg.cholesky(H))).sum()

    # Use the common solution only for initialization. Profile opening,
    # incidence and the trajectory separately within each fitted subset.
    z = solve(h0, sc, 8)
    return z, solve


def rank(fit, sc, size):
    h, v, H, g, l = fit
    cov = np.linalg.inv(H)
    mean = h + cov @ g
    col = 4 + np.arange(2 * len(size)).reshape(-1, 2)
    rel = size[:, None] / sc[col]
    I = np.eye(2)
    V = cov[col[:, :, None], col[:, None, :]]
    K = I + (I - V) * rel[:, None, :] * rel[:, :, None]
    b = rel * mean[col]
    invb = np.linalg.solve(K, b[:, :, None])[:, :, 0]
    score = 0.5 * (invb * b).sum(1) - np.log(np.linalg.cholesky(K).diagonal(axis1=1, axis2=2)).sum(
        1
    )
    seeds = np.broadcast_to(mean, (len(size), len(sc))).copy()
    seeds += np.einsum("aij,aj->ai", cov[:, col].transpose(1, 0, 2), invb * rel)
    return score, seeds * sc


def evaluate(
    *,
    h0,
    v0,
    H0,
    g0,
    l0,
    field,
    sc,
    az,
    iv,
    A,
    B,
    C,
    a,
    n,
    Y,
    d,
    beam,
    R,
    L,
    base,
    ids,
    q,
    i,
    pool,
    root,
    time,
    t,
    ran,
    theta,
    optimize,
    **rest,
):
    op = np.interp(R - time, ran, theta)
    beta = np.clip(1.0 / (1.344 * np.cos(op)), 0.05, 0.99999)
    mom = (139.57039 if beam == "pion" else 938.27208816) * beta / np.sqrt(1.0 - beta * beta)
    size = np.clip(70.0 / mom, 0.025, 0.14)
    full = (h0, v0, H0, g0, l0)
    trial, seed = rank(full, sc, size)
    root.update(peak=trial.max(), odds=logsumexp(trial) - np.log(d), d=d)
    if trial.max() < -np.log(9.0):
        return root, None
    p, _, _, modules, sets = geometry(beam)
    masks = [v[0] for v in sets]
    folds = [splitfit(mask, field, h0, sc, az, iv, A, B, C, a, n, Y, d) for mask in masks]
    if not all(folds):
        return root, None
    parts = [rank(z, sc, size) for z, _ in folds]
    cum = parts[0][0] + parts[1][0]
    # These profiles share a path. Their product is used to propose a
    # common depth, never as independent evidence for the scatter.
    chosen = []
    for j in [trial.argmax(), cum.argmax(), *(u.argmax() for u, m in parts)]:
        if all(abs(j - a) > 1 for a in chosen):
            chosen.append(int(j))
    raw = pool(q) / GAIN

    def renew(fit, solve, prop, j):
        col = 4 + j * 2 + np.arange(2)
        scale = sc.copy()
        scale[col] = np.hypot(scale[col], size[j])
        s = prop[j]
        if np.linalg.norm(s[col]) > 0.27:
            s = fit[0] * sc
        h, v, H, g, score = solve(s / scale, scale, 8)
        return v, h * scale, score - fit[-1]

    result = []
    fractions = []
    for j in chosen:
        depth = time[j]
        sl = slice(4 + 2 * j, 6 + 2 * j)
        v, psi, gain = renew(full, optimize, seed, j)
        logp, p, F, gap, diff, mu = v
        steps = psi[:-2].reshape(-1, 2)
        u = steps[1 : j + 2].sum(0)
        w = u + steps[j + 2]
        entry = (
            PORT
            + np.r_[steps[0] + steps[1] * depth + np.maximum(0.0, depth - time) @ steps[2:], depth]
        )
        opening = op[j] + psi[-2] + (depth / L - 0.5) * psi[-1]
        if (
            not 0.0 < opening < np.arccos(1.0 / 1.344)
            or max(np.linalg.norm(u), np.linalg.norm(w)) > 0.35
        ):
            continue
        try:
            geo = assess(
                entry,
                np.r_[u, 1.0],
                np.r_[w, 1.0],
                np.degrees(opening),
                np.degrees(opening),
                disks=False,
            )
        except ValueError as ex:
            if "Outside" in str(ex):
                continue
            raise
        edge = np.searchsorted(t[:, 0], depth)
        halves = np.stack([F[:edge].sum(0), F[edge:].sum(0)])
        weight = halves.sum(1)
        arms = (1.0 - diff) * halves + diff * weight[:, None] / n
        shares = base[:, None] * arms[:, i].T / p[i, None]
        assert np.allclose(shares.sum(1), base, atol=1.0e-8)
        expected = mu * weight
        signal = (q @ shares) * (1.0 - diff) / GAIN
        pull = (signal - 0.8 * expected) / np.sqrt(1.0 + 0.8 * expected * DSP)
        high = (signal - 1.2 * expected) / np.sqrt(1.0 + 1.2 * expected * DSP)
        cv = []
        ll = []
        mode = []
        best = []
        pred = np.zeros(n)
        held = np.zeros(n)
        for mask, (z, solve), (profile, x) in zip(masks, folds, parts):
            a1, s, delta = renew(z, solve, x, j)
            q0, q1 = z[1][1][~mask], a1[1][~mask]
            q0 = q0 / q0.sum()
            q1 = q1 / q1.sum()
            total = Y[~mask].sum()
            dif = (Y[~mask] * np.log(q1 / q0) - total * (q1 - q0)) / DSP
            pred[~mask] = dif
            # Alternative prediction using the total PMT charge with a fixed
            # non-beam component. Measured residuals never seed a new kink.
            ambient = np.maximum(raw[~mask] - Y[~mask], 0.0)
            old = ambient + total * q0
            new = ambient + total * q1
            held[~mask] = (raw[~mask] * np.log(new / old) - new + old) / DSP
            cv.append(dif.sum())
            ll.append(delta)
            mode.append(s[sl])
            best.append(time[profile.argmax()])
        m, z = mode
        cosine = m @ z / max(1.0e-12, np.linalg.norm(m) * np.linalg.norm(z))

        def remove(x):
            return x.sum() - np.bincount(modules, weights=x).max()

        def support(c):
            return np.minimum(1.0, pool(c * np.maximum(q, 1.0))).sum()

        info = dict(
            j=j,
            depth=depth,
            opening=np.degrees(opening),
            turn=geo["angle_deg"],
            pitch=geo["score"],
            wall=geo["L_in_cm"],
            vertex=entry.tolist(),
            inside=min(depth, L - depth) * np.sin(opening),
            gain=gain,
            bf=trial[j],
            fold=cum[j],
            weak=min(ll),
            joint=sum(ll),
            agree=cosine,
            dist=max(abs(np.array(best) - depth)),
            separation=abs(best[0] - best[1]),
            cv=sum(cv),
            block=min(cv),
            held=held.sum(),
            repeat=remove(pred),
            other=remove(held),
            sites=min(map(support, shares.T)),
            predicted=expected.min(),
            pull=pull.min(),
            high=high.max(),
            ambient=diff,
        )
        result.append(info)
        fractions.append(shares[:, 0])
    if not result:
        return root, None
    root.update(fits=result)
    return root, np.column_stack(fractions)


def measure(Z, beam, times, F, b, previous):
    if beam == "muon" or not b or F.shape[1] > 4:
        return
    g = Z["groups"]
    if np.minimum(2.0, g["charges"]) @ F[:, b] < 30.0:
        return
    return initial(
        dict(groups=dict(g, fractions=F), beam_column=b), beam, None, investigate=evaluate
    )
