"""Test all possible identities for the incident column. Fit each with
a measured entry spot and track in water and ask how much the first part
of the track improves the explanation, after profiling the broad light.
"""

import numpy as np
from ..tracks.emitting_chord import Chain
from .unbroken import grids, solve, basis
from ..tracks.edge_track import module
from ..tracks.path_duel import water, kinetic, GAIN, DSP, M
from .mass_bend import margin
from ..views.network_view import neighbors

PITCH = 7.9883


def project(g, F, beam, times):
    p, n, rev, *_ = water(beam)
    q = g["charges"]
    ix = rev[g["pmt_ids"]]
    obs = np.asarray(times)[g["input_indices"]]
    blocks = module(beam)

    def pool(y):
        return np.bincount(ix, weights=y, minlength=len(p))

    Y = pool(q / GAIN)
    K = neighbors(beam)
    G, e, R, L, limit, _, wall = grids(beam)
    m = M[beam]
    u = np.array([0.0, 0.0, 1.0])
    weighted = G @ np.sqrt(np.stack([pool(v * q / GAIN) for v in F[:, 1:].T], axis=1)).astype("f")
    c = np.clip(weighted / np.maximum(0.01, e[:, None]), np.sqrt(0.8), np.sqrt(1.2))
    power = 2.0 * weighted * c - e[:, None] * c * c
    assert F.shape[1] == 2
    for j in range(1, F.shape[1]):
        x = F[:, j]
        y = pool(x * q / GAIN)
        X = basis(beam, y)
        ambient = solve(beam, y, X, 0.0, 0.0, ambient=True)
        base = X @ np.array([ambient["sky"], ambient["local"]])
        seed = []
        for i in np.argsort(-power[:, j - 1])[:75]:
            if L[i] < 2 or R[i] < margin(m):
                continue
            if all(abs(R[i] - R[k]) > 11.0 or abs(L[i] - L[k]) > 8.0 for k in seed):
                seed.append(i)
            if len(seed) >= 3:
                break
        if not seed:
            return None
        cases = []

        def trial(l, r):
            if l < 2 or l > min(wall, r) or r < margin(m):
                return
            f = Chain([(m, r, l, u)], y, X, p, n)
            Q = f.optimize(f.scale)
            cases.append((Q["score"], f, Q))

        for i in seed:
            trial(L[i], R[i])
        if not cases:
            return None
        _, f, Q = max(cases, key=lambda h: h[0])
        _, r, l, _ = f.arms[0]
        for shift in (-4.0, 4.0):
            trial(l + shift, r)
            trial(min(l, r + shift), r + shift)
        best, f, Q = max(cases, key=lambda h: h[0])
        _, r, l, _ = f.arms[0]
        S = f.bin(Q["mu"])
        mu = Q["v"]

        pos, d = f.split(Q["x"][:-3])
        t = f.flight[f.i] + np.linalg.norm(p[f.j] - pos[f.i], axis=1) * (1.388 / 29.9792458)
        dt = obs - (f.bin(t * Q["mu"]) / np.maximum(1.0e-15, S))[ix]
        w = np.minimum(q, 2.0) * x * (S / mu)[ix]
        order = np.argsort(dt)
        mid = dt[order[np.searchsorted(w[order].cumsum(), w.sum() * 0.5)]]
        timing = w @ np.minimum(9.0, (dt - mid) ** 2) / max(0.001, w.sum())
        membership = x * (S / mu)[ix]

        def robust(d):
            v = np.bincount(blocks, weights=d)
            return v.sum() - v.max()

        def likelihood(a, b, data):
            return (data * np.log(a / b) - a + b) / DSP

        # The average of alternate neighbours is a broad comparator,
        # independent of the tested PMT value. Require both the integrated
        # profile and measured start to survive module removal.
        contrast = likelihood(mu, base, y)
        known = np.maximum(0.0, Y - y)
        pedestal = 0.8 * (K @ known) + (0.2 * known.sum() + 1.0) / len(Y)
        whole = likelihood(mu + pedestal, base + pedestal, Y)
        penalty = contrast.sum() - best + ambient["score"]

        def early(D):
            mask = np.clip(0.5 + (D - f.depth) / f.ds, 0.0, 1.0)
            A = f.bin(Q["mu"] * mask[f.i])
            diff = likelihood(mu, np.maximum(0.0001, mu - A), y)
            # Allow smooth light to replace the emission at the entrance.
            alt = likelihood(mu, np.maximum(0.0001, mu - A + K @ A), y)
            raw = A / mu
            count = y @ raw
            return dict(
                prefix=diff.sum(),
                held=robust(diff),
                distinct=robust(alt),
                seen=count,
                expected=A.sum(),
                frac=count / max(0.001, Y @ raw),
                shortfall=(A.sum() - count) / np.sqrt(1.0 + A.sum() * DSP),
            )

        a = early(PITCH)
        b = early(2.0 * PITCH)
        t0 = Q["x"][:-3]
        info = dict(
            j=j,
            length=l,
            rg=r,
            energy=kinetic(r, m),
            score=best - ambient["score"],
            arrival=mid,
            timing=timing,
            robust=robust(contrast) - penalty,
            risk=penalty,
            full=whole.sum() - penalty,
            covered=robust(whole) - penalty,
            observed=y.sum(),
            direct=y @ (S / mu),
            expected=S.sum(),
            near=y @ (S / mu) / max(0.001, y.sum()),
            agreement=2.0 * (w.sum()) / max(0.001, np.minimum(q, 2.0) @ (membership + x)),
            offset=np.linalg.norm(t0[:2]),
            angle=np.degrees(np.linalg.norm(t0[2:4])),
            gain=Q["w"][-3],
            entry=a["held"],
            arc=a["distinct"],
            earlyFrac=a["frac"],
            count=a["seen"],
            pull=a["shortfall"],
            longer=b["held"],
            broad=b["distinct"],
            lateFrac=b["frac"],
            more=b["seen"],
            pull2=b["shortfall"],
        )
        # The same start and range were tried more than once. Give each
        # distinct physical path a single weight, then average conditional
        # direct fractions using the relative marginal light likelihoods.
        used = set()
        total = 0.0
        direct = np.zeros_like(S)
        broad = np.zeros_like(S)
        field = np.zeros_like(S)
        for cost, model, fit in sorted(cases, key=lambda s: -s[0]):
            _, ran, ln, _ = model.arms[0]
            token = (round(ran, 4), round(ln, 4))
            if token in used or cost < best - 30.0:
                continue
            used.add(token)
            weight = np.exp(cost - best)
            light = model.bin(fit["mu"])
            pred = fit["v"]
            rest = np.maximum(0.00001, pred - light)
            # A diffuse component with a neighbouring part and a uniform part.
            # Permit compound light where even the best path is too narrow.
            # Only credit neighbouring excess at the fitted local-to-core ratio.
            halo = K @ light
            rho = min(1.0, max(0.0, float(fit["w"][-1])))
            tail = np.minimum(rest, rho * halo)
            direct += weight * light / pred
            broad += weight * np.minimum(1.0, (light + tail) / pred)
            field += weight * light
            total += weight
        direct = np.clip(direct / total, 0.0, 1.0)
        broad = np.clip(broad / total, 0.0, 1.0)
        field /= total
        # Include silent PMTs and hold out each tube when predicting the
        # competing rate. Use both a charge profile and a full pulse test.
        contam = np.maximum(Y - field, 0.0)
        bg0 = 0.8 * (K @ contam) + (0.2 * contam.sum() + 1.0) / len(Y)
        charge = field / (field + bg0)
        info.update(
            alternatives=len(used),
            volume=total,
            local=float(Q["w"][-1]),
            diffuse=float(Q["w"][-2]),
            field=float(np.sum(field)),
            beamPE=float(y @ direct),
            returned=float(y @ (1.0 - broad)),
            halo=float(y @ (broad - direct)),
            otherPE=float(known @ charge),
        )
        return info, np.clip(np.column_stack((direct[ix], broad[ix], charge[ix])), 0.0, 1.0)
