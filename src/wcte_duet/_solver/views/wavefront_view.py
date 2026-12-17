"""Coherence of an outgoing wavefront in local and global time differences."""

import numpy as np
from scipy.special import logsumexp
from ..beam.beam_kink import water
from ..beam.beam_profile import profile
from .radiance_view import PORT
from .network_view import neighbors, select
from .isolated_view import rules as existing


def clocks(W, beam, tt, trial):
    if not W["beam_column"] or W["count"] < 2 or beam == "muon":
        return []
    g = W["groups"]
    b = W["beam_column"]
    F = g["fractions"]
    q = g["charges"]
    ids = g["pmt_ids"]
    p, norm, rev, *_ = water(beam)
    i = rev[ids]

    r = p[i]
    t = tt[g["input_indices"]]
    w = F * np.minimum(q, 2.0)[:, None]
    vertex = np.array([0.0, 0.0, profile(ids, q, F[:, [0, b]], beam)[1][0]])
    if trial and "best" in trial:
        vertex = np.array(trial["best"]["xyz"]) - PORT
    else:
        d = W["geometry_q"]["mixed"]["original_record"]
        e = d.get("entry")
        if e and d.get("physical") == d.get("beam_before") and e.get("end_cm") is not None:
            vertex = np.array(e["end_cm"]) + [0.0, 0.0, 134.8763]
    c = 29.9792458
    dist = np.maximum(0.001, np.linalg.norm(r - vertex, axis=1))
    res = t - 1.388 * dist / c
    # Same single-PMT time resolution as search/throughgoing.py. Gaussian
    # broadening at lengths from half to two water radiation lengths.
    sig2 = (1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355**2
    levels = np.array([0.0, 0.5, 1.0, 2.0]) * 36.08 / c
    spread = levels * 1.388 / np.sqrt(3.0)
    # Use other instruments in the same neighbourhood. Pair terms are
    # correlated, so only score directions, never interpret as odds.
    K = neighbors(beam)[i, :][:, i].tocoo()
    K.eliminate_zeros()
    j, l = K.row, K.col
    assert (i[j] != i[l]).all()

    def diffs(u):
        v = (sig2[j] + sig2[l])[:, None] + 2.0 * spread**2
        noise = 1.0 / 30.0
        err = (u[j] - u[l])[:, None]
        return np.log(0.95 * np.exp(-0.5 * err**2 / v) / np.sqrt(2.0 * np.pi * v) + 0.05 * noise)

    same = diffs(res)
    rows = []
    for col in range(1, F.shape[1]):
        if col == b:
            continue
        w0 = w[:, col]
        weight = F[:, col]
        u = w0 / w0.sum()
        a = u @ ((r - vertex) / dist[:, None])
        a /= max(np.linalg.norm(a), 1.0e-6)
        # For a conversion displaced by l at speed c, include both its
        # flight time and the changed optical distance to each receiver.
        z = levels * c
        delay = (
            z[:, None] / c
            + 1.388 * (np.linalg.norm(r - vertex - z[:, None, None] * a, axis=2) - dist) / c
        )
        T = res[None, :] - delay
        shift = u @ T.T
        var = sig2[None, :] + spread[:, None] ** 2
        logp = np.log(
            0.95 * np.exp(-0.5 * (T - shift[:, None]) ** 2 / var) / np.sqrt(2.0 * np.pi * var)
            + 0.05 / 15.0
        )
        global_ll = logp @ weight

        def stats(v):
            return float(v[0] - logsumexp(v[1:]) + np.log(len(v) - 1))

        # Estimate a local residual per occupied tube. A charge cluster on
        # one PMT cannot by itself increase the measured coherence.
        rate = K.data * weight[l]
        s = np.bincount(j, weights=rate, minlength=len(q))
        pair = weight[j] * rate / np.maximum(1.0e-10, s[j])
        v = pair @ same
        # An extra-scatter or a diffuse field does not have to move as a
        # complete group. Compare with an additive local broad component.
        mixture = np.logaddexp(same[:, 0], same[:, 2]) - np.log(2.0)
        narrow = pair @ (same[:, 0] - mixture)
        normv = float(weight @ (1.0 / sig2))
        avg = float(weight @ (res / sig2) / normv)
        T2 = weight @ ((res - avg) ** 2 / sig2) / max(1.0, weight.sum() - 1.0)
        rows.append(
            dict(
                j=col,
                local=stats(v),
                global_ll=stats(global_ll),
                pair_weight=pair.sum(),
                narrow=narrow,
                chi=T2,
                votes=float((weight * (s > 0.0)).sum()),
                absorb=global_ll[0] - global_ll[1:].max(),
                shift=shift.tolist(),
            )
        )
    return rows


def policies(pre, z):
    original = existing(pre)["restoreC"]
    linked = pre["path"]
    H = pre["h"] > pre["e"]
    isol = pre["coherence"] > pre["around"]
    closest = z["local"] > 0.0
    allhit = z["global_ll"] > 0.0
    together = closest and allhit
    favour = (z["local"] + z["global_ll"]) > 0.0
    ll = pre["h"] - pre["e"]
    joint = ll + z["global_ll"]
    return dict(
        nearO=linked or (original and closest),
        timeO=linked or (original and allhit),
        broadO=linked or (original and (closest or allhit)),
        bothO=linked or (original and together),
        clockO=linked or (original and favour),
        jointO=linked or (joint > 0 and (isol or pre["from_X"])),
        extraO=linked or (H and together) or (original and (allhit or closest)),
        narrowO=linked or (original and z["narrow"] > 0.0),
        guardO=linked or (original and (pre["from_X"] or together)),
        stableO=linked or (original and (allhit or H)),
        allO=linked or (allhit and closest),
    )


def readout(W, b, rows, ts, mode):
    assert len(rows) == len(ts)
    return select(W, b, {r["j"]: policies(r, t)[mode] for r, t in zip(rows, ts, strict=True)})
