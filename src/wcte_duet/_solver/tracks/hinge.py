"""Fit a common 3D boundary before and after a direction or speed change.
All hypotheses see the same light, including pulses previously unassigned.
The grid and depth integration are approximations. A second, stronger
single-path fit is restarted from the inferred turn to reject local optima.
"""

from .hinge_path import Path, background, logsumexp, water, GAIN, DSP, np, PITCH
from ..beam.upstream import predicted, grids
from ..light.pulse_law import Receivers
from ..sharing.secondary_budget import occupancy
from .edge_track import module
from .parallax_track import contrast


def score(x):
    return x["z"]["score"] if x else -np.inf


def best(seq):
    return max(seq, key=score)


def compare(beam, raw, other, L, R, wall):
    data = background(beam, raw, other)

    def simple(l):
        return Path(beam, l, max(R, l)).fit(data)

    # Both competitors may change residual range coherently with the end
    # of the finite luminous path. Fit adjacent stopping lengths as checks.
    nulls = [simple(l) for l in (L, L - 0.5 * PITCH, L + 0.5 * PITCH) if 9.0 <= l <= wall]
    if not nulls or not best(nulls):
        return
    base = best(nulls)
    o = base["obj"]
    if o.k < 4:
        return

    def at(j, loss=True, delta=0.0):
        m = Path(beam, o.L, o.R, j, loss)
        return m.fit(data, base, delta)

    # A two-cell spacing followed by local single-cell refinement.
    loc = np.unique(np.r_[np.arange(1, o.k - 1, max(2, int(np.ceil(o.k / 13)))), o.k - 2])
    if not len(loc):
        return

    def pair(j):
        a = at(j, False)
        b = at(j, True, min(o.R * 0.2, 36.0))
        return a, b

    opt = {j: pair(j) for j in loc}

    def objective(j):
        return score(best(opt[j]))

    def top():
        return max(opt, key=objective)

    j = top()
    for p in range(max(1, j - 2), min(o.k - 1, j + 3)):
        if p not in opt:
            opt[p] = pair(p)
    j = top()
    # Check the no-loss initialization as well as a larger loss.
    opt[j] = (opt[j][0], best([opt[j][1], at(j), at(j, True, min(0.5 * o.R, 80.0))]))
    j = top()
    alt = best(opt[j])
    a = alt["obj"]
    z = alt["z"].copy()
    # Restart with all ordinary scattering pulls and nuisance coordinates
    # of the broken fit. Distribute the turn across its nearest two nodes.
    seed = base["w"].copy()
    m = o.m
    seed[:m] = alt["w"][:m]
    seed[m : m + 2] = alt["w"][a.m : a.m + 2]
    seed[-3:] = alt["w"][-3:]
    D = len(o.scale) - 2
    ix = np.argsort(abs((np.arange(D) + 0.5) * o.L / D - j * o.ds))[:2]
    for v in ix:
        seed[4 + 2 * v : 6 + 2 * v] += alt["w"][m : m + 2] * 0.0325 / o.scale[v + 2]
    warm = o.fit(data, start=seed)
    smooth = best([base, warm])
    z["restart"] = score(smooth) - score(base)
    # Average over tested depths, with a quadrature weight per grid site.
    keys = np.array(sorted(opt))
    w = np.diff(np.r_[0.5, 0.5 * (keys[1:] + keys[:-1]), o.k - 1.5])
    weights = np.log(w / w.sum())
    grid = np.array([[score(x) - score(smooth) for x in opt[p]] for p in keys])
    b = logsumexp(grid, axis=1) - np.log(2.0)
    total = logsumexp(weights + b)
    pp = np.exp(b + weights - total)
    mid = o.ds * (keys @ pp)
    z.update(
        bf=total,
        peak=score(alt) - score(smooth),
        width=o.ds * np.sqrt(((keys - mid / o.ds) ** 2) @ pp),
        turn_score=logsumexp(grid[:, 0] + weights),
        loss_score=logsumexp(grid[:, 1] + weights),
        over_turn=score(alt) - max(score(x[0]) for x in opt.values()),
        mass=pp[abs(keys - j) * o.ds < PITCH].sum(),
        gain=z["mode"] - smooth["z"]["mode"],
        drift=smooth["z"]["stop"],
        prior=smooth["z"]["cost"],
        seed=R,
        fitted=smooth["z"]["range"],
        trials=len(opt),
        lead=j * o.ds,
        cell=o.ds,
    )
    A = alt["light"][:j].sum(0)
    B = alt["light"][j:].sum(0)
    # A posterior average over the tested locations independent of any
    # reference label. Keep the raw MAP and averaged division separate.
    mix = np.zeros_like(A)
    mixA = np.zeros_like(A)
    t = 0.0
    for l, p in zip(keys, pp):
        local = best(opt[l])
        light = local["light"]
        u = light[:l].sum(0)
        v = light.sum(0)
        mix += p * u / np.maximum(v, 1.0e-20)
        mixA += p * u / local["mu"]
        t += p
    assert abs(t - 1.0) < 1.0e-6
    return z, A, B, smooth["mu"], alt["mu"], mix, mixA


def measure(Z, beam, times, F, b):
    if beam == "muon" or not b:
        return
    g = Z["groups"]
    q = g["charges"]
    w = np.minimum(q, 2.0)
    ids = g["pmt_ids"]
    if w @ F[:, b] < 30.0 or len(np.unique(ids[F[:, b] > 1.0e-10])) < 30:
        return
    pos, n, rev, *_ = water(beam)
    idx = rev[ids]
    mod = module(beam)

    def pool(x):
        return np.bincount(idx, weights=x, minlength=len(pos))

    Y = pool(q * F[:, b] / GAIN)
    raw = pool(q / GAIN)
    other = pool(q * np.maximum(0.0, 1.0 - F[:, 0] - F[:, b]) / GAIN)
    fit = predicted(beam, Y)
    if not fit:
        return
    r = fit[0]
    L, R = r["length"], r["rg"]
    if L < 10.0 or R < L:
        return
    tested = compare(beam, raw, other, L, R, grids(beam)[-1])
    if not tested:
        return
    z, A, B, R, S, mix, mixA = tested
    law = Receivers(raw * GAIN)
    gain, area = law.split(R, S)
    for key, points in [("pe", gain), ("area", area), ("pulse", gain - area)]:
        a, h, j = contrast(points, raw, mod)
        z.update({key: a, key + "_held": h, key + "_pull": j})
    ratio = A / np.maximum(1.0e-20, A + B)
    x = F[:, b] * ratio[idx]
    y = F[:, 0] * (A / S)[idx]
    post = F[:, b] - x
    avg = F[:, b] * np.clip(mix[idx], 0.0, 1.0)
    grey = F[:, 0] * np.clip(mixA[idx], 0.0, 1.0)
    z["tag"] = b
    z["before"] = w @ x
    z["grey"] = w @ y
    z["tail"] = w @ post
    for name, d in [
        ("pre", x + y),
        ("inside", x),
        ("out", post),
        ("avg", avg + grey),
        ("late", F[:, b] - avg),
    ]:
        z[name], z[name + "_sd"], z[name + "_pass"] = occupancy(ids, q, np.clip(d, 0.0, 1.0))
    quiet = raw == 0.0
    total = A + B
    z.update(
        silent=A[quiet].sum(),
        actual=raw @ (A / S),
        miss=(0.8 * A.sum() - raw @ (A / S)) / np.sqrt(1.0 + DSP * A.sum()),
        core=(Y @ (total / S)) / max(0.001, Y.sum()),
        expected=A.sum(),
        after=B.sum(),
        clean=(Y @ (A / S)) / max(0.001, raw @ (A / S)),
        nextclean=(Y @ (B / S)) / max(0.001, raw @ (B / S)),
    )
    return z, np.column_stack([x, y, post, avg, grey])
