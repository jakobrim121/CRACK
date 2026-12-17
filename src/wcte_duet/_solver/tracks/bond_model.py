"""Fit a common 3D boundary before and after a direction or speed change.
All hypotheses see the same light, including pulses previously unassigned.
The grid and depth integration are approximations. A second, stronger
single-path fit is restarted from the inferred turn to reject local optima.
"""

from .hinge_path import Path, background, logsumexp, water, GAIN, DSP, np, PITCH
from ..beam.upstream import grids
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
    return z, A, B, smooth, alt, mix, mixA, opt, grid, keys, weights


def overlap(A, B, w):
    return 2.0 * (w @ np.minimum(A, B)) / max(0.001, w @ (A + B))


def measure(Z, beam, times, F, b, starts):
    if beam == "muon" or not b or not starts:
        return
    assert starts["tag"] == b
    g = Z["groups"]
    q = g["charges"]
    w = np.minimum(q, 2.0)
    ids = g["pmt_ids"]
    pos, n, rev, *_ = water(beam)
    idx = rev[ids]
    mod = module(beam)

    def pool(x):
        return np.bincount(idx, weights=x, minlength=len(pos))

    raw = pool(q / GAIN)
    law = Receivers(raw * GAIN)
    W = grids(beam)[-1]
    rows = []
    cols = []
    for s in starts["rows"]:
        j = s["j"]
        a = F[:, b]
        y = F[:, j]
        total = a + y
        other = pool(q * np.maximum(0.0, 1.0 - F[:, 0] - total) / GAIN)
        out = compare(beam, raw, other, s["length"], s["rg"], W)
        if not out:
            continue
        z, A, B, smooth, alt, mix, mixA, opt, grid, keys, weights = out
        R = smooth["mu"]
        S = alt["mu"]
        # Compare evidence near the actual split with evidence for an
        # unrelated best kink elsewhere in the event.
        vals = []
        for l in keys:
            local = best(opt[l])
            light = local["light"]
            u = light[:l].sum(0)
            v = light.sum(0)
            pre = (u / np.maximum(1.0e-20, v))[idx]
            fit = pre * total
            vals.append([overlap(fit, a, w), overlap(total - fit, y, w), w @ fit])
        vals = np.array(vals)
        agree = vals[:, :2].mean(1)
        k = agree.argmax()
        depth = keys * z["cell"]
        where = depth[k]
        near = np.abs(depth - where) <= PITCH
        weights = np.exp(weights) * near
        h = weights / weights.sum()
        alt_score = logsumexp(grid, axis=1) - np.log(2.0)
        z.update(
            fixed=alt_score[k],
            local_bf=logsumexp(alt_score[near] + np.log(h[near])),
            aligned=agree[k],
            inside=where,
            agreed=agree[keys == alt["obj"].cut][0],
            in_window=abs(z["depth"] - where) <= PITCH,
            span=s["assigned"],
            frac=s["right"] / (s["left"] + s["right"]),
        )
        u0 = smooth["light"].sum(0)
        v0 = u0 / R
        ay = pool(q * total / GAIN)
        pre0 = smooth["light"][smooth["obj"].t <= PITCH].sum(0)
        z.update(
            capture=(ay @ v0) / max(0.001, raw @ v0),
            coverage=(ay @ v0) / max(0.001, ay.sum()),
            shape=2.0 * np.sqrt(ay * u0).sum() / max(0.001, ay.sum() + u0.sum()),
            gain0=smooth["z"]["amp"],
            sky0=smooth["z"]["sky"],
            dir0=smooth["z"]["direction"],
            entry0=smooth["z"]["entry"],
            missing=(0.8 * u0.sum() - raw @ v0) / np.sqrt(1.0 + DSP * u0.sum()),
            expected_entry=pre0.sum(),
            observed_entry=ay @ (pre0 / R),
            start1=pool(w * a) @ (pre0 / R),
            start2=pool(w * y) @ (pre0 / R),
            start_all=pool(w) @ (pre0 / R),
            j=j,
            tag=b,
            left=w @ a,
            right=w @ y,
            original_bf=max(s["logbf"], s["all_logbf"]),
            original_peak=max(s["peak"], s["all_peak"]),
            original_cut=max(s["fixed"], s["all_fixed"]),
            delay=s["delay"],
            rms=s["rms"],
        )
        gain, area = law.split(R, S)
        for key, points in [("pe", gain), ("area", area), ("pulse", gain - area)]:
            l, f, gain_pull = contrast(points, raw, mod)
            z.update({key: l, key + "_held": f, key + "_pull": gain_pull})
        first = total * np.clip(mix[idx], 0.0, 1.0)
        for name, c in [("pre", first), ("late", total - first)]:
            z[name], _, z[name + "_pass"] = occupancy(ids, q, c)
        rows.append(z)
        cols.extend([first, v0[idx], (A / np.maximum(1.0e-20, A + B))[idx] * total])
    if rows:
        return dict(tag=b, rows=rows), np.column_stack(cols)
