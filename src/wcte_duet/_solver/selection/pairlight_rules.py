"""Post-fit alternatives. An electromagnetic source is kept in inclusive
light. Only its hadronic count and corresponding charge are suppressed."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def decisions(r):
    t = np.log(19.0)

    def better(k, cut=t):
        return r[k] > cut and r[k + "_held"] > 0.0

    def support(h):
        return (
            r[h + "_dice"] > 0.5
            and r[h + "_dice"] > r[h + "_other"]
            and r[h + "_support"] >= minimum_pmts()
        )

    def test(key, lab):
        if not support(lab) or not better(key) or not better(key + "_pulse"):
            return {}
        shape = r[lab + "_shape"] > t
        local = (
            better(key + "_local", 0.0)
            and better(key + "_area", 0.0)
            and better(key + "_mark", 0.0)
        )
        distance = r[lab + "_d"] > 7.9883
        prefer = r[lab + "_dice"] > r[lab + "_had"]
        held = min(r[key + "_held"], r[key + "_pulse_held"])
        strong = held > t
        out = dict(
            solo=True,
            clear=shape,
            compact=local,
            contrast=shape and local,
            travel=shape and distance,
            match=shape and prefer,
            confirmed=local and shape and prefer,
            firm=local and strong and shape and distance,
            stable=prefer and distance and strong and local,
            displaced=local and shape and distance,
        )
        return {k: held for k, v in out.items() if v}

    out = {}
    for side, key, col in [("left", "first", r["j"]), ("right", "second", r["k"])]:
        for name, score in test(side, key).items():
            out[name] = (score, (col,))
    if not support("first") or not support("second"):
        return out
    two = (r["j"], r["k"])
    free = better("free") and better("free_pulse")
    if free:
        out["free"] = (min(r["free_held"], r["free_pulse_held"]), two)
    if not r["constrained"]:
        return out
    favored = (
        better("fixed") and better("fixed_pulse") and better("primary") and better("secondary")
    )
    if not favored:
        return out
    held = min(r["fixed_held"], r["fixed_pulse_held"])
    shape = min(r["first_gain"], r["second_gain"]) > 0.0
    common = better("fixed_area", 0.0) and better("fixed_mark", 0.0)
    module = better("fixed_local", 0.0)
    both = min(r["d1"], r["d2"]) > 7.9883
    visible = min(r["first_dice"], r["second_dice"]) > 0.75
    mass = abs(np.log(max(1.0e-6, r["mass_scale"]))) < np.log(1.5)
    match = min(r["first_dice"] - r["first_had"], r["second_dice"] - r["second_had"]) > 0.0
    budget = r["energy"] <= r["limit"]
    strong = held > t
    joint = dict(
        pair=True,
        area=common,
        sharp=common and module,
        core=shape,
        outside=both,
        enough=strong,
        agreement=match,
        good=visible,
        shared=match and module,
        axis=both and module and common,
        energy=budget,
        conversion=shape and common,
        valid=shape and common and module and both,
        consistent=mass and budget,
        distinct=both and strong and shape,
        independent=free,
        verified=common and both and visible and strong,
    )
    out.update({n: (held, two) for n, v in joint.items() if v})
    return out


def remove(F, b, cols):
    assert b not in cols and min(cols) > 0
    G = np.delete(F, cols, axis=1)
    G[:, 0] += F[:, cols].sum(1)
    t = b - sum(j < b for j in cols)
    assert t > 0 and np.array_equal(F[:, b], G[:, t])
    assert np.allclose(G.sum(1), 1.0, rtol=0.0, atol=1.0e-8) and G.min() >= -1.0e-9
    return G, t


def options(z, F, b, Y, ids, active):
    assert z["tag"] == b and Y.shape == (len(F), 0)
    alltests = {}
    for r in z["rows"]:
        for key, v in decisions(r).items():
            alltests[key] = max(alltests.get(key, (-np.inf, ())), v)
    return {"pairlight_" + key: remove(F, b, c) for key, (s, c) in alltests.items()}
