"""Resolve entrance charge with a simultaneous optical fit on all PMTs.

Both arms share one estimated transverse vertex. The outgoing arm can
instead be a gamma followed by a charged lepton, allowing a displacement
along the emitted direction. Quantities use cm, radians and MeV.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.special import logsumexp
from ..beam.unbroken import block, water, optics, DSP, GAIN, neighbors
from .prong_scatter import Arm, rays, chart, M, PORT, module
from .path_duel import radiant, tables
from ..ring_geometry import towall_cm
from ..beam.anchor_light import ownership


def propagation(beam, L, R):
    # Derivative of the incident track's transverse endpoint with respect
    # to the standard normal entry offset, pointing and each scattering kick.
    d = max(2, min(14, int(np.ceil(L / 9.0))))
    t = (np.arange(d) + 0.5) * L / d
    r, v, _ = optics(beam)
    step = np.sqrt(np.maximum(1.0e-10, -np.diff(np.interp(R - L * np.arange(d + 1) / d, r, v))))
    J = np.zeros((3, 2 * (2 + d) + 1))
    J[0, :-1:2] = J[1, 1:-1:2] = np.r_[3.0, L * 0.030, step * (L - t)]
    return J


def arms(beam, L, R, y, spec):
    p, n, *_ = water(beam)
    r, v, th = optics(beam)
    u = np.array(spec["axis"])
    sp = spec["sp"]
    k = spec["ke"]
    x = np.array([0.0, 0.0, L])
    m = spec["shift"]
    length = min(spec["s"], towall_cm(x + PORT, u)[0] - m)
    if sp in M:
        length = min(length, radiant(k, M[sp]))
    if length < 1.0 or not (0.0 <= L < R):
        return
    turn = propagation(beam, L, R)
    if L == 0.0:
        dn = turn.shape[1]

        def fa(h):
            return np.zeros_like(y), None, None

        def ja(s, t):
            return np.zeros((len(y), dn))
    else:
        dn, fa, ja, _ = block(beam, L, R)
    assert turn.shape[1] == dn
    f = Arm(rays(p, n, x), x, u, length, sp, k, m, spec["amp"], y, None, spec["avg"])
    if not len(f.i):
        return
    # Parameterize the common vertex once. A conversion may also move
    # longitudinally. Keep its displacement uncertainty one-sided at zero.
    shift = sp == "electron"
    keep = slice(2 if shift else 3, None)
    axes = np.vstack([chart(u), u])
    f.E = np.column_stack([f.E[:, :3] @ (axes @ turn), f.E[:, keep] * f.scale[keep]])
    d = f.E.shape[1]
    f.scale = np.ones(d)
    ran, ke, *_ = tables(M[beam])
    cut = R - np.interp(ke[0] + 30.0, ke, ran)
    if sp in M:
        r2, e2, *_ = tables(M[sp])
        remain = radiant(k, M[sp]) - np.interp(e2[0] + 30.0, e2, r2)
    else:
        remain = length

    def evaluate(h, derivative=False):
        a, s, t = fa(h[:dn])
        b, w, z = f.field(h)
        if derivative:
            da = ja(s, t)
            g = z * w * f.iv
            db = f.derivatives(g)
            return a, b, da, db
        if L > 0:
            count = len(s)
            eligible = np.clip(cut * count / L - np.arange(count), 0.0, 1.0)
            left = eligible @ s
        else:
            left = np.zeros_like(a)
        dt = length / len(f.t)
        right = f.bin(w * np.clip((remain - f.t[f.i]) / dt + 0.5, 0.0, 1.0))
        return a, b, left, right

    return evaluate, d, dn, turn


def fit(beam, L, R, spec, y, X):
    obj = arms(beam, L, R, y, spec)
    if not obj:
        return
    evaluate, d, dn, turn = obj
    electron = spec["sp"] == "electron"
    # Same charged track calibration and noise floor for both emissions.
    # Conversion cores have a larger normalization uncertainty.
    bias = np.r_[np.zeros(d), 1.0, 1.0, 0.0, 0.0]
    precision = np.r_[np.ones(d), 1.0 / 0.15**2, 1.0 / (0.45 if electron else 0.15) ** 2, 0.0, 0.0]
    z = np.r_[np.zeros(d), 1.0, 1.0, 0.05, 0.65]
    low = np.r_[np.full(d, -4.0), 0.8, 0.3 if electron else 0.8, 0.008, 0.0]
    high = np.r_[np.full(d, 4.0), 1.2, 2.0 if electron else 1.2, 1.0, 1.5]
    if electron:
        low[dn] = max(-4.0, -spec["shift"] / 5.0)

    def target(h):
        a, b, left, right = evaluate(h[:d])
        g = h[-4:]
        v = g[0] * a + g[1] * b + X @ g[2:]
        value = (y @ np.log(v) - v.sum()) / DSP - 0.5 * precision @ ((h - bias) ** 2)
        return value, v, left * g[0], right * g[1], a * g[0], b * g[1]

    def deriv(h, state):
        a, b, da, db = evaluate(h[:d], True)
        J = np.column_stack([h[-3] * db, a, b, X])
        J[:, :dn] += h[-4] * da
        v = state[1]
        H = np.diag(precision + 1.0e-7) + (J.T / (v * DSP)) @ J
        return H, J.T @ (y / v - 1.0) / DSP - precision * (h - bias)

    S = target(z)
    for it in range(11):
        H, g = deriv(z, S)
        free = ~(((z <= low) & (g <= 0.0)) | ((z >= high) & (g >= 0.0)))
        t = np.zeros(len(z))
        t[free] = np.linalg.solve(H[np.ix_(free, free)], g[free])
        if g @ t < 0.01:
            break
        for rate in (1.0, 0.5, 0.25, 0.125, 0.0625):
            h = np.clip(z + rate * t, low, high)
            trial = target(h)
            if trial[0] > S[0]:
                z, S = h, trial
                break
        else:
            break
    H, _ = deriv(z, S)
    # Marginalize constrained transport and calibration parameters, profile
    # sky and neighbouring light identically in all hypotheses.
    logdet = (
        np.log(np.diag(np.linalg.cholesky(H[:-2, :-2]))).sum() - 0.5 * np.log(precision[:-2]).sum()
    )
    peak, v, left, right, a, b = S
    assert np.max((left + right) / v) < 1.0 + 1.0e-8
    return dict(
        peak=peak,
        score=peak - logdet,
        v=v,
        left=left / v,
        right=right / v,
        beam=a,
        tail=b,
        vertex=(turn @ z[:dn] + [0.0, 0.0, L]).tolist(),
        length=L,
        amp=z[-4],
        out=z[-3],
        sky=z[-2],
        local=z[-1],
    )


def hypotheses(z):
    a = z.get("direct")
    b = z.get("branch")
    result = []
    if a:
        result.append(
            dict(
                sp=a["material"],
                ke=a["opening_KE"],
                axis=a["axis"],
                s=a["length"],
                avg=True,
                shift=0.0,
                amp=1.0,
            )
        )
    if b:
        result.append(
            dict(
                sp=b["material"],
                ke=b["h_e"],
                axis=b["axis"],
                s=b["h_len"],
                avg=b["h_average"],
                shift=0.0,
                amp=1.0,
            )
        )
        result.append(
            dict(
                sp="electron",
                ke=b["e_e"],
                axis=b["photon"],
                s=b["e_len"],
                avg=b["e_average"],
                shift=b["depth"],
                amp=np.clip(b["e_amp"], 0.4, 2.0),
            )
        )
    return result


def surface(beam, s, ids, q, F, b, meta):
    v, Y = meta
    # Keep all previous groups protected on readout. For the likelihood,
    # light outside the two proposed sources estimates the broad nuisance.
    p, n, rev, *_ = water(beam)
    ix = rev[ids]
    union = F[:, b] + F[:, 0]

    def pool(x):
        return np.bincount(ix, weights=x, minlength=len(p))

    new = Y[:, 0]
    K = neighbors(beam)
    y = pool(q / GAIN)
    other = pool(q * np.maximum(0.0, 1.0 - np.maximum(F[:, b], new)) / GAIN)
    X = np.column_stack((np.full(len(p), max(0.001, y.mean())), K @ other))
    R = s["range"]
    L = s["length"]
    # Profile a common depth for each kinematic alternative, including
    # the possibility that all appreciable light belongs to the daughter.
    upper = min(max(5.0, 1.5 * L + 2.0), R - 0.01, 58.0)
    if upper < 1.0:
        return
    step = np.clip(upper / 12.0, 0.5, 3.0)
    lengths = np.linspace(0.0, upper, max(4, int(round(upper / step)) + 1))
    results = []
    for spec in hypotheses(v):
        candidates = [h for depth in lengths if (h := fit(beam, depth, R, spec, y, X))]
        if len(candidates) < 2 or candidates[0]["length"] > 0.0:
            continue
        scores = np.array([t["score"] for t in candidates])
        # A flat prior in positive path length. Compare no path by a
        # separate marginal evidence instead of assigning a point mass.
        evidence = logsumexp(scores[1:]) - np.log(len(lengths) - 1)
        results.append((spec, candidates, evidence, scores[0]))
    if not results:
        return
    rank = max(range(len(results)), key=lambda i: results[i][2])
    best, entries, value, zero = results[rank]
    h = max(
        (i for i, t in enumerate(results) if t[0]["sp"] != "electron"),
        key=lambda i: results[i][2],
        default=None,
    )
    e = next((i for i, t in enumerate(results) if t[0]["sp"] == "electron"), None)
    r = dict(
        index=rank,
        tag=b,
        sp=best["sp"],
        fits=len(results),
        start=L,
        search=upper,
        step=lengths[1],
        short=v["short"],
        secure=v["expected"] - 1.645 * v["err"] >= minimum_pmts(),
        stable=v["stable"],
        available=v["available"],
        prior=v["prior"],
        over=v["pull"],
        previous=v["old_agree"],
        baseline=v["expected"],
        delta=value - max(t[3] for t in results),
    )
    if h is not None and e is not None:
        r.update(charged=results[h][2] - results[e][2])
    mods = module(beam)

    def posterior(entries):
        scores = np.array([a["score"] for a in entries[1:]])
        w = np.exp(scores - logsumexp(scores))
        at = entries[1 + int(np.argmax(w))]
        probs = w @ np.stack([z["left"] for z in entries[1:]])
        tail = w @ np.stack([z["right"] for z in entries[1:]])
        length = np.array([z["length"] for z in entries[1:]])
        delta = (y * np.log(at["v"] / entries[0]["v"]) - at["v"] + entries[0]["v"]) / DSP
        eff = np.array(
            [ownership(ids, q, np.minimum(union, u["left"][ix]))[0] for u in entries[1:]]
        )
        claim = np.minimum(union, probs[ix])
        right = np.minimum(union - claim, tail[ix])
        hits, ds = ownership(ids, q, claim)
        after, err = ownership(ids, q, right)
        remaining = np.maximum(0.0, F[:, b] - claim)
        obs = q @ remaining
        report = dict(
            length=w @ length,
            low=length[np.searchsorted(np.cumsum(w), 0.16)],
            high=length[np.searchsorted(np.cumsum(w), 0.84)],
            peak=at["length"],
            vertex=at["vertex"],
            pe=q @ claim,
            arm_pe=q @ right,
            last=obs,
            hits=hits,
            sigma=ds,
            eligible=w @ (eff >= minimum_pmts()),
            other=after,
            error=err,
            flux=at["beam"].sum(),
            outgoing=at["tail"].sum(),
            noise=at["sky"],
            local=at["local"],
            gain=at["score"] - entries[0]["score"],
            held=delta.sum() - np.bincount(mods, weights=delta).max(),
            overlap=(q @ np.minimum(remaining, right)) / max(0.001, obs),
        )
        return report, claim, right

    report, claim, right = posterior(entries)
    r.update(report)
    r.update(charged_arm=h is not None)
    if h is not None and h != rank:
        report2, left2, right2 = posterior(results[h][1])
        r["alternative"] = report2
    else:
        left2 = claim
        right2 = right
    return r, np.column_stack([claim, right, left2, right2, new])


def measure(Z, beam, times, F, b, previous, extra):
    if beam == "muon" or not b or not previous or not extra:
        return
    s, Y = previous
    v, q = extra
    if not (v.get("branch") or v.get("direct")):
        return
    if not v["short"] and (v["length"] > 40.0 or v["pull"] < -2.0):
        return
    g = Z["groups"]
    return surface(beam, s, g["pmt_ids"], g["charges"], F, b, extra)
