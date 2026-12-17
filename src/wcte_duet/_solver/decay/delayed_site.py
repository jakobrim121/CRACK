"""Use a separated optical flash as an independent test of a stopped muon.
The pulse position is estimated from times with a free clock. Prompt photons
never enter the delayed event, and delayed light is never added to a ring.
"""

from wcte_duet.settings import minimum_pmts
from ..time_islands import mode, survey, earlier, select
from ..beam_material import stopping
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize

C = 29.9792458
SLOW = 1.388 / C
PORT = np.array([0.0, -42.476249695, -134.8763])
MU = 105.6583755


@lru_cache(1)
def rest():
    end = MU * (1.0 / np.sqrt(1.0 - 1.0 / 1.344**2) - 1.0)
    e = np.geomspace(0.1, end, 1025)
    return float(np.sum(np.diff(e) / stopping(0.5 * (e[1:] + e[:-1]), MU)) * 0.1)


def possible(a):
    return (
        a.get("sites", 0) >= minimum_pmts()
        and a.get("modules", 0) >= 3
        and a.get("held", 0.0) >= 5.0
    )


def fit(ids, q, time, first, second=None):
    pos = survey()[1][ids] + PORT
    base = np.median(time)
    t = time - base
    w = np.minimum(2.0, q)
    iv = 1.0 / (0.55**2 + (1.50**2 + 2.10**2 / np.maximum(0.25, q)) / 2.355**2)
    modules, labels = np.unique(ids // 100, return_inverse=True)
    labels = labels.ravel()
    # Normalize across most luminous modules without permitting one mPMT
    # to fix every coordinate of the second vertex.
    w = w / np.maximum(1.0, np.bincount(labels, weights=w)[labels] / 8.0)

    def predict(x):
        d = pos - x[:3]
        r = np.sqrt(1.0e-6 + np.sum(d * d, axis=1))
        u = t - x[3] - r * SLOW
        p = 0.85 * np.sqrt(iv / (2.0 * np.pi)) * np.exp(-0.5 * iv * u * u)
        total = p + 0.15 / 15.0
        direct = p / total
        dv = w * direct * u * iv
        grad = np.r_[(dv / r) @ d * SLOW, -np.sum(dv)]
        return np.log(total * 15.0) * w, grad, direct, u, r

    def solve(guess, prior=None, sigma=15.0):
        x = np.r_[guess, np.median(t - SLOW * np.linalg.norm(pos - guess, axis=1))]

        def objective(v):
            vals, g, *_ = predict(v)
            nll = -vals.sum()
            if prior is not None:
                d = v[:3] - prior
                nll += 0.5 * d @ d / sigma**2
                g[:3] += d / sigma**2
            return nll, g

        # Scale the free flash time into optical path-length units.
        units = np.r_[1.0, 1.0, 1.0, SLOW]

        def fn(u):
            h, g = objective(u * units)
            return h, g * units

        box = [(-165.0, 165.0)] * 3 + [(-30.0 / SLOW, 10.0 / SLOW)]
        opt = minimize(
            fn,
            x / units,
            method="L-BFGS-B",
            bounds=box,
            jac=True,
            options={"maxiter": 60, "ftol": 1.0e-10},
        )
        return -float(opt.fun), opt.x * units

    proposals = [np.zeros(3), first]
    if second is not None:
        proposals.append(second)
    value, x = max((solve(u) for u in proposals), key=lambda t: t[0])
    ll, grad, weight, u, r = predict(x)
    d = (pos - x[:3]) / r[:, None]
    J = np.column_stack([d * SLOW, -np.ones(len(d))])
    H = J.T @ ((w * iv * weight)[:, None] * J) + np.eye(4) * 1.0e-8
    errors = np.sqrt(np.maximum(0.0, np.diag(np.linalg.inv(H))[:3]))
    bright = d.T @ (w * weight)
    axis = bright / max(1.0e-6, np.linalg.norm(bright))
    field = np.eye(3) - np.outer(axis, axis)
    info = dict(
        x=x[:3].tolist(),
        time=x[3],
        support=w @ weight,
        sites=sum(weight > 0.5),
        error=float(np.linalg.norm(errors)),
        compact=np.linalg.norm(bright) / w.sum(),
        held=value - np.bincount(labels, weights=ll).max(),
        value=value,
        r68=np.percentile(abs(u), 68.0),
        extent=np.linalg.norm(x[:2]),
        axial=x[2],
    )
    for name, stop in [("full", first), ("mu", second)]:
        if stop is None:
            continue
        offset = x[:3] - stop
        # A stopped decay electron travels some distance before producing
        # its measured centroid. Allow emission along its observed axis.
        back = float(np.clip(axis @ offset, 0.0, 20.0))
        s, anchor = solve(stop, stop + back * axis)
        z = predict(anchor)[0]
        gain = ll - z
        info[name] = dict(
            distance=np.linalg.norm(offset),
            chord=np.linalg.norm(offset - back * axis),
            loss=value - s,
            held=np.sum(gain) - np.bincount(labels, weights=gain).max(),
            along=axis @ offset,
            across=np.linalg.norm(field @ offset),
            stop=stop.tolist(),
        )
    return info


def measure(raw, q, t, ix, space, sp, track, chain):
    if sp == "muon" or not len(ix):
        return {}
    q = np.asarray(q, float)
    t = np.asarray(t, float)
    raw = np.asarray(raw, int)
    a, Y = select(raw, q, t, ix, space)
    late = a["late"]
    orig = earlier(a)
    n = 0
    prior = None
    start = ix
    # For multi-pulse events, check for another still-earlier pulse with
    # the same requirement. The current 15 ns benchmark stays untouched.
    while earlier(a):
        n += 1
        prior = a["early"]
        start = Y[:, 0].astype(int)
        a, Y = select(raw, q, t, start, space)
        if n > 40:
            raise RuntimeError("nondecreasing times")
    z = dict(shift=orig, earliest=prior, n=n, late=late)
    if not possible(late):
        return z
    mp, pos = survey()
    ids = raw
    if space == "wcsim":
        ids = np.where((ids >= 0) & (ids < len(mp)), mp[np.clip(ids, 0, len(mp) - 1)], -1)
    use = (
        (ids >= 0)
        & (ids < len(pos))
        & np.isfinite(pos[np.clip(ids, 0, len(pos) - 1), 0])
        & (q > 0.0)
        & np.isfinite(q)
        & np.isfinite(t)
    )
    cuts = t[ix]
    j = np.flatnonzero(use & (t > cuts.max() + 30.0))
    dt = mode(t[j], q[j])
    arr = j[(t[j] >= dt - 8.0) & (t[j] < dt + 7.0)]
    assert len(arr) == late["n"] and not np.intersect1d(arr, ix).size
    if track:
        m = track["full"]
        first = np.array(m["xyz"]) + np.array(m["tangent"]) * rest()
    else:
        first = np.zeros(3)
    second = None
    if chain:
        d = chain["decay"]
        second = np.array(d["vertex"]) + (d["after"] + rest()) * np.array(d["secondary"])
    z["fit"] = fit(ids[arr], q[arr], t[arr], first, second)
    return z
