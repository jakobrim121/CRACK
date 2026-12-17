"""After a short beam is found, test its previously assigned light at the
new vertex as a separate charged daughter. Keep the full inclusive view.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .channel_track import assess, water, neighbors, GAIN, module, rays, lookup, M, PORT
from ..beam.unbroken import solve
from .prong_scatter import analyze
from .parallax_track import analyze as test_arms
from ..selection.bloom_rules import variants
from ..ring_geometry import H, N


def evaluate(beam, q, ids, B, new, s):
    # No measurements assigned to a different prior prong are available.
    old = np.maximum(0.0, B - new)
    w = np.minimum(2.0, q)
    p, n, rev, *_ = water(beam)
    ix = rev[ids]
    K = neighbors(beam)

    def pool(v):
        return np.bincount(ix, weights=v, minlength=len(p))

    def support(f):
        return min(
            len(np.unique(ids[f > 1.0e-10])), np.minimum(1.0, pool(f * np.maximum(1.0, q))).sum()
        )

    signal = pool(q * old / GAIN)
    y = pool(q * (1.0 - new) / GAIN)
    other = np.maximum(0.0, y - signal)
    remain = pool(w * old)
    note = dict(
        sites=support(old), prompt=support(new), light=w @ old, kept=w @ new, extra=signal.sum()
    )
    if note["sites"] < minimum_pmts() or note["prompt"] < 15.0:
        return note, None
    # Profile the primary again at the chosen slice to obtain the direction
    # and vertex and the beam energy there, before fitting the residual.
    Y = pool(q / GAIN)
    X = np.column_stack([np.full(len(p), max(0.002, Y.mean())), K @ y])
    l, r = s["length"], s["range"]
    result, _, _, _ = solve(beam, Y, X, l, r)
    x = np.array(result["xyz"]) - PORT
    if np.any(N @ (x + PORT) > H + 0.001):
        return note, None
    axis = np.array(result["tangent"])
    ran, ke, _ = lookup(M[beam])
    ki = float(np.interp(r - l, ran, ke))
    note.update(v=x.tolist(), axis=axis.tolist(), energy=ki)
    R = rays(p, n, x)
    mod = module(beam)
    sky = 0.9 * (K @ other) + (0.1 * other.sum() + 1.0) / len(p)
    args = (R, x, mod, remain, y, sky, signal, beam, ki, axis)
    direct = assess(*args)
    mask = None
    if direct:
        note["direct"], candidate = direct
        mask = candidate[ix, None]
    arm = test_arms(*args)
    if arm:
        note["arm"] = arm
    branch = analyze(*args)
    if branch:
        note["branch"] = branch
    return note, mask


def measure(Z, beam, times, F, b, previous):
    if beam == "muon" or not previous or not b:
        return
    s, Y = previous
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    flags, opts = variants(s, Y, F, b, g["fractions"], Z["beam_column"], ids, q)
    if (
        not flags
        or not flags["stable"]
        or flags["pull"] <= 2.0
        or not (flags["early"] or s["agreement"] < 0.5)
    ):
        return
    if "port_challenge" in opts:
        mode = "port_challenge"
    elif "port_early_high" in opts:
        mode = "port_early_high"
    elif "port_less" in opts:
        mode = "port_less"
    else:
        return
    new = opts[mode]
    note, mask = evaluate(beam, q, ids, F[:, b], new, s)
    note.update(
        mode=mode,
        tag=int(b),
        length=s["length"],
        origin=s["origin"],
        confidence=s["gain"],
        agreement=s["agreement"],
        old=s["old"],
        charge=s["charge"],
        pull=flags["pull"],
        height=s["coverage"],
    )
    return note, np.column_stack([new, mask]) if mask is not None else new[:, None]
