"""Compare timing of unclaimed pion light with a natural stop or earlier source.
Use the measured range and time reference only. A late photon may have been
produced by a capture and is not by itself evidence for an in-flight interaction.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from functools import lru_cache
from ..beam.beam_kink import water
from ..beam.beam_profile import profile
from ..beam_material import stopping
from ..views.radiance_view import PORT
from ..beam.unbroken import measure as fit
from ..ring_geometry import N, H, unit

M = 139.57039
C = 29.9792458
G = 1.388 / C


@lru_cache(1)
def table():
    low = M * (1.0 / np.sqrt(1.0 - 1.0 / 1.344**2) - 1.0)
    E = np.unique(np.r_[np.geomspace(0.5, low, 4097), np.geomspace(low, 4000.0, 4097)])
    mid = 0.5 * (E[1:] + E[:-1])
    beta = np.sqrt(1.0 - (M / (mid + M)) ** 2)
    cm = 0.1 * np.diff(E) / stopping(mid, M)
    d = np.r_[0.0, np.cumsum(cm)]
    t = np.r_[0.0, np.cumsum(cm / (C * beta))]
    return (
        d - d[np.searchsorted(E, low)],
        t,
        E,
        np.interp(low + 30.0, E, d) - d[np.searchsorted(E, low)],
    )


def median(x, w):
    o = np.argsort(x)
    return x[o[min(len(o) - 1, np.searchsorted(w[o].cumsum(), 0.5 * w.sum()))]]


def sky(pos, t, centers, delays):
    d = np.sqrt(
        np.maximum(
            0.0001, (pos * pos).sum(1) + np.sum(centers**2, 1)[:, None] - 2.0 * centers @ pos.T
        )
    )
    return t[None, :] - (delays[:, None] + G * d), d


def test(g, b, times, independent, X):
    ids = g["pmt_ids"]
    q = g["charges"]
    F = g["fractions"]
    w = np.minimum(2.0, q)
    if not b or w @ F[:, b] < 15:
        return
    B = F[:, b]
    raw = q @ (1.0 - B)
    if raw < 15.0:
        return
    S, A, U, V, t1, t2 = X.T
    # Retain only residual light for which both the measured assignment
    # and the fully independent path indicate an alternate source.
    pre = np.maximum(S / A, U / V)
    weight = (1.0 - B) * (1.0 - pre)
    n = w @ weight
    if n < 15.0 or len(np.unique(ids[weight > 0.5])) < minimum_pmts():
        return
    anchor = w * B * np.minimum(S / A, U / V) * (t1 > 0.0) * (t2 > 0.0)
    if anchor.sum() < 15.0:
        return
    p, norm, rev, *_ = water("pion")
    pos = p[rev[ids]]
    obs = np.asarray(times)[g["input_indices"]].astype(float)
    t0 = median(obs - 0.5 * (t1 + t2), anchor)
    t = obs - t0
    var = (1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355**2
    spread = median(np.abs(t - 0.5 * (t1 + t2)), anchor) / 0.67448975
    floor = np.clip(spread**2 - median(var, anchor), 0.0, 1.0)
    # Calculate the sub-Cherenkov extension independently of the fitted
    # angular library. There are two full-range estimates and two shortened
    # paths. Treat most distal propagation as a nuisance, not a PID input.
    full = independent["full"]
    cut = independent["cut"]
    a, l, r = profile(ids, q, F[:, [0, b]], "pion")
    l, r = l[0], r[0]
    R, T, E, pad = table()
    r += pad
    fullrg = full["rg"]
    cutrg = cut["rg"]
    front = np.array(full["xyz"]) - PORT
    v = np.r_[full["pos"], 0.0]
    u = unit(front - v)
    stop = front - R[0] * unit(full["tangent"])
    # Both path solutions estimate entry coordinates. Keep the inferred
    # stops and test an early start of the radiating shower separately.
    sources = [stop, v + u * (r - R[0]), np.array(cut["xyz"]) - PORT, v + l * u]
    delays = [
        np.interp(fullrg, R, T),
        np.interp(r, R, T),
        np.interp(cutrg, R, T) - np.interp(cutrg - cut["length"], R, T),
        np.interp(r, R, T) - np.interp(r - l, R, T),
    ]
    # Also consider a small grid of possible releases between the beam
    # port and its stop. At each point keep the appropriate
    # flight time on the measured pion path.
    tmax = min(full["length"], r, fullrg)
    seg = np.linspace(0.1, 0.99, 13) * tmax
    for depth in seg:
        sources.append(v + u * depth)
        delays.append(np.interp(fullrg, R, T) - np.interp(fullrg - depth, R, T))
    origins = np.array(sources)
    delay = np.array(delays)
    valid = ((origins + PORT) @ N.T <= H + 0.01).all(1)
    if not valid[:2].any() or not valid[2:].any():
        return
    delta, dist = sky(pos, t, origins, delay)
    # The first pulse from many photons is early. Use median time and a
    # spread of source models to avoid a one-channel clock excursion.
    err = np.sqrt(0.55**2 + var + floor)
    active = np.flatnonzero(weight > 1.0e-9)
    W = w * weight
    votes = W[active]
    area = np.minimum(1.0, np.bincount(rev[ids], weights=W, minlength=len(p))).sum()

    def score(allow):
        # Fit a common temporal offset with a prior from the beam clock and
        # the unobserved final displacement. A broad flat component allows
        # indirect light. Use equal normalized support for both alternatives.
        sig = np.sqrt(err**2 + allow**2)
        z = delta[:, active]
        rows = []
        models = []
        for off in np.linspace(-1.5, 1.5, 13):
            P = (
                0.75
                * np.exp(-0.5 * ((z - off) / sig[active]) ** 2)
                / (np.sqrt(2.0 * np.pi) * sig[active])
                + 0.25 / 15.0
            )
            ll = np.log(P)
            rows.append(ll @ votes)
            models.append(ll)
        offsets = np.linspace(-1.5, 1.5, 13)
        scores = np.array(rows) - 0.5 * (offsets[:, None] / np.hypot(0.35, allow)) ** 2
        scores[:, ~valid] = -1.0e10
        ix = np.argmax(scores, axis=0)
        val = scores.max(0)
        e = int(val[:2].argmax())
        j = 2 + int(val[2:].argmax())
        adv = val[j] - val[e]
        pull = offsets[ix[e]]
        diff = votes * (models[ix[j]][j] - models[ix[e]][e])
        mod = np.bincount(ids[active] // 100, weights=diff)
        # Negative time shift means pulses arrive earlier than the fitted stop.
        residual = median(delta[e], W)
        stopfit = median(abs(delta[e] - residual), W)
        cutfit = median(abs(delta[j]), W)
        delta_m = np.maximum(-2.0, np.minimum(2.0, -delta[e] / sig))
        earliest = W @ delta_m / np.sqrt(max(1.0, W @ W))
        return dict(
            score=adv,
            held=adv - mod.max(),
            offset=pull,
            stop=e,
            cut=j,
            early=earliest,
            bias=residual,
            scatter=stopfit,
            cut_bias=median(delta[j], W),
            cut_width=cutfit,
            cut_t=delay[j],
            stop_t=delay[e],
            depth=origins[j, 2],
            ahead=origins[e, 2] - origins[j, 2],
            time_adv=delay[e] - delay[j],
            strength=val[j] + np.log(15.0) * votes.sum(),
        )

    # A second, broad timing model allows additional gamma conversion distance.
    narrow = score(0.0)
    broad = score(0.75)
    return dict(
        narrow=narrow,
        broad=broad,
        area=area,
        beam=float(w @ B),
        support=n,
        charge=float(q @ weight),
        raw=float(raw),
        observed=q.sum(),
        delta=independent["delta"],
        anchor=anchor.sum(),
        t0=t0,
        floor=floor,
        range_full=fullrg,
        range_profile=r,
        span=full["length"],
        end=l,
        cut_length=cut["length"],
        full_cost=full["cost"],
        cut_cost=cut["cost"],
        agreement=float(abs(fullrg - r)),
        through=bool(full["length"] < fullrg - 1.0),
    ), None


def measure(Z, beam, times):
    if beam != "pion" or not Z["beam_column"]:
        return
    v = fit(Z, beam, times)
    if not v:
        return
    return test(Z["groups"], Z["beam_column"], times, *v)
