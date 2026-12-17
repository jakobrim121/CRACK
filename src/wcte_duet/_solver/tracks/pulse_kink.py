"""Profile one angular impulse with compound PE charge and silent receivers.
The current incoming group seeds the fit and fixes the available partition.
Every actual charge enters the rate test. A separate model accounts for
overlying non-beam light. No true direction, energy or event number is used.
"""

from .ordered_scatter import measure as profile, GAIN, PORT, assess, DSP
from ..light.pulse_law import Receivers
from .edge_track import module
from ..views.network_view import neighbors
from scipy.special import logsumexp
import numpy as np

PITCH = 7.9883


def fit(
    *,
    h0,
    H0,
    v0,
    sc,
    root,
    az,
    q,
    ids,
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
    delta,
    A,
    B,
    C,
    a,
    **kwargs,
):
    fired = pool(q)
    law = Receivers(fired)
    other = np.maximum(0.0, fired / GAIN - Y)
    # Kernel has no self weight. One constant and one smooth component
    # float in both hypotheses. Fit global efficiency jointly with them.
    K = neighbors(beam)
    local = K @ other
    ambient = np.full(n, 0.003 + 0.1 * other.mean() + 0.03 * M / n)
    mat = np.vstack([local, ambient])
    size = np.r_[sc, 0.14, 0.40, 0.65]
    start = np.r_[h0, 0.0, 0.0, 0.0]
    eye = np.eye(len(start))

    # The linearized angular map includes the translation that follows
    # each deflection. The scattering prior remains on all smooth angles.
    def state(h, S):
        p = h * S
        b = p[:-5].reshape(-1, 2)
        gap = delta - (A @ b) @ az.T - a * ((B @ b) @ az.T) - (C @ p[-5:-3])[:, None]
        alpha = np.exp(np.clip(p[-3:], -5.0, 5.0))
        F = alpha[0] * flux * np.exp(-0.5 * gap * gap * iv)
        sky = alpha[1:, None] * mat
        mu = F.sum(0) + sky.sum(0)
        ll, g = law.pulse(mu)
        return ll.sum() - 0.5 * (h @ h), mu, g, F, gap, sky

    def curve(h, S, v):
        _, mu, g, F, gap, sky = v
        U = F * gap * iv
        u = A.T @ U + B.T @ (a * U)
        J = (
            np.column_stack(
                ((u.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.T @ C, F.sum(0), sky.T)
            )
            * S
        )
        H = eye + (J.T / (DSP * mu)) @ J
        return H, J.T @ g - h

    def solve(h, S, k):
        v = state(h, S)
        for _ in range(k):
            H, g = curve(h, S, v)
            step = np.linalg.solve(H, g)
            if g @ step < 0.02:
                break
            for frac in (1.0, 0.5, 0.25, 0.125):
                q1 = h + frac * step
                if (
                    np.linalg.norm(q1[2:4] * S[2:4]) > 0.18
                    or np.max(np.abs(q1[-3:] * S[-3:])) > 3.0
                ):
                    continue
                v1 = state(q1, S)
                if v1[0] > v[0]:
                    v = v1
                    h = q1
                    break
            else:
                break
        H, g = curve(h, S, v)
        return h, v, H, g, v[0] - np.log(np.diag(np.linalg.cholesky(H))).sum()

    full = solve(start, size, 10)
    h, v, H, g, l0 = full
    root.update(
        amplitude=np.exp(h[-3] * size[-3]),
        neighbour=np.exp(h[-2] * size[-2]),
        floor=np.exp(h[-1] * size[-1]),
    )
    # Resolve the discontinuity at a direction change between successive
    # chords. Integrate the two transverse components under a broad normal,
    # with scales set by the fitted beta and trial transverse momenta.
    tau = np.interp(R - time, ran, theta)
    beta = np.clip(1.0 / (1.344 * np.cos(tau)), 0.05, 0.99999)
    mom = (139.57039 if beam == "pion" else 938.27208816) * beta / np.sqrt(1.0 - beta * beta)
    trials = np.array([35.0, 90.0])
    scales = np.clip(trials[None, :] / mom[:, None], 0.015, 0.16)
    js = np.repeat(np.arange(d), len(trials))
    idx = 4 + 2 * js[:, None] + np.arange(2)
    cov = np.linalg.inv(H)
    u = h + cov @ g
    rel = scales.ravel()[:, None] / size[idx]
    V = cov[idx[:, :, None], idx[:, None, :]]
    T = np.eye(2) + (np.eye(2) - V) * rel[:, None, :] * rel[:, :, None]
    y = rel * u[idx]
    r = np.linalg.solve(T, y[:, :, None])[:, :, 0]
    evidence = 0.5 * (r * y).sum(1) - np.log(np.linalg.cholesky(T).diagonal(axis1=1, axis2=2)).sum(
        1
    )
    levers = np.minimum(time, L - time) * np.sin(tau)
    viable = levers[js] >= 0.5 * PITCH
    if not viable.any():
        return root, None
    evidence[~viable] = -np.inf
    logsum = logsumexp(evidence) - np.log(viable.sum())
    root.update(peak=evidence.max(), linear=logsum)
    if evidence.max() < -np.log(5.0):
        return root, None
    options = []
    for j in np.argsort(-evidence):
        if not viable[j] or len(options) >= 3:
            break
        if any(abs(js[j] - js[m]) <= 1 for m, _ in options):
            continue
        S = size.copy()
        S[idx[j]] = np.hypot(S[idx[j]], scales.ravel()[j])
        h1 = (u + cov[:, idx[j]] @ (rel[j] * r[j])) * size / S
        z = solve(h1, S, 8)
        options.append((int(j), z))
    best, result = max(options, key=lambda v: v[1][-1])
    h1, v1, H1, g1, l1 = result
    S = size.copy()
    S[idx[best]] = np.hypot(S[idx[best]], scales.ravel()[best])
    loc = js[best]
    depth = float(time[loc])
    p = h1 * S
    b = p[:-5].reshape(-1, 2)
    entry = b[0]
    before = b[1 : 2 + loc].sum(0)
    after = before + b[loc + 2]
    pos = entry + b[1] * depth + np.maximum(0.0, depth - time) @ b[2:]
    vertex = PORT + np.r_[pos, depth]
    op = tau[loc] + p[-5] + (depth / L - 0.5) * p[-4]
    if (
        op <= 0.0
        or op > np.arccos(1.0 / 1.344)
        or max(np.linalg.norm(before), np.linalg.norm(after)) > 0.35
    ):
        return root, None
    try:
        geo = assess(
            vertex,
            np.r_[before, 1.0],
            np.r_[after, 1.0],
            np.degrees(op),
            np.degrees(op),
            disks=False,
            pitch_cm=PITCH,
        )
    except ValueError as ex:
        if "Outside" in str(ex):
            return root, None
        raise
    log, occ = law.split(v[1], v1[1])
    charge = log - occ
    mod = module(beam)
    change = v1[1] - v[1]
    F = v1[3]
    lead = F[t[:, 0] < depth].sum(0)
    follow = F[t[:, 0] >= depth].sum(0)
    mu = lead + follow
    # Preserve all assigned beam fractions. Diffuse tails without ray
    # support split in proportion to the estimated direct yields.
    proportion = (lead + 1.0e-9 * lead.sum() / mu.sum()) / (mu + 1.0e-9)
    x = base * proportion[i]
    support = [np.minimum(1.0, pool(np.maximum(1.0, q) * s)).sum() for s in (x, base - x)]
    light = [s @ q / GAIN for s in (x, base - x)]
    exp = np.array([lead.sum(), follow.sum()])

    def score(v, key):
        u = np.bincount(mod, weights=v)
        root.update(
            {
                key: v.sum(),
                key + "_held": v.sum() - u.max(),
                key + "_pull": v.sum() / np.sqrt(1.0 + u @ u),
                key + "_bright": v[change > 0].sum(),
                key + "_dim": v[change < 0].sum(),
            }
        )

    score(log, "pulse")
    score(occ, "occ")
    score(charge, "mark")
    adjusted = l1 - l0 + (logsum - evidence.max())
    root.update(
        delta=l1 - l0,
        bf=adjusted,
        direction=np.degrees(np.linalg.norm(b[loc + 2])),
        depth=depth,
        angle=geo["angle_deg"],
        opening=np.degrees(op),
        pitch=geo["score"],
        wall=geo["L_in_cm"],
        lever=levers[loc],
        nsite=min(support),
        inc=light[0],
        out=light[1],
        inc_exp=exp[0],
        out_exp=exp[1],
        lowpull=np.min((light - exp) / np.sqrt(1.0 + DSP * exp)),
        highpull=np.max((light - exp) / np.sqrt(1.0 + DSP * exp)),
        kept=np.minimum(2.0, q) @ x / np.maximum(0.01, np.minimum(2.0, q) @ base),
        margin=np.exp(p[-3]),
        spread=np.sqrt(np.sum(np.diag(np.linalg.inv(H1))[idx[best]] * S[idx[best]] ** 2)),
        end_slope=np.linalg.norm(before),
        port=np.linalg.norm(entry),
        first=p[2],
        side=p[3],
        trials=len(options),
    )
    return root, x[:, None]


def measure(Z, beam, times, F, b):
    if beam not in ("proton", "pion") or not b or F.shape[1] > 4:
        return
    g = dict(Z["groups"], fractions=F)
    if np.minimum(2.0, g["charges"]) @ F[:, b] < 55.0:
        return
    if len(g["pmt_ids"]) != len(np.unique(g["pmt_ids"])):
        return
    revised = dict(Z, groups=g, beam_column=b)
    r = profile(revised, beam, times, investigate=fit)
    if not r:
        return
    z, p = r
    z.update(tag=b, groups=F.shape[1] - 1)
    return z, p
