"""Merge decisions within the secondary set. No ring-count target is an input."""

import numpy as np


def decisions(r):
    t = np.log(19.0)

    def yes(k):
        return r[k] > t and r[k + "_held"] > 0.0

    ok = (
        yes("predict")
        and yes("baseline")
        and r["support"] > 0.50
        and r["delay"] < 1.0
        and r["time"] < 2.0
    )
    if not ok:
        return []
    continuous = r["common"] > 0.5 and 0.25 < r["order"] < 0.75 and r["ks"] < 0.5
    direct = r["core"] > 0.5 and abs(r["pull"]) < 3.0
    comp = yes("joint") and r["all"] > 0.0
    shape = yes("pulse") and r["pulse_area"] > 0.0
    bright = r["total"] > 0.75 and r["similarity"] > 0.65
    spread = yes("digit") and r["cell"] > 0.0
    coherent = spread and continuous
    consistent = r["joint"] > -t and r["all"] > -t
    score = dict(
        simple=continuous,
        spread=coherent,
        held=coherent and comp,
        optical=comp and shape,
        full=comp and shape and continuous,
        sharp=comp and shape and coherent,
        track=comp,
        depth=comp and continuous,
        core=comp and direct,
        strong=comp and direct and bright and continuous,
        aligned=bright and coherent and consistent,
        overlap=bright and coherent,
        charge=comp and bright,
        separate=shape and coherent,
        one=continuous and consistent,
        digit=coherent and consistent,
        light=coherent and direct,
        profile=bright and continuous and consistent,
        precise=direct and coherent and consistent and bright,
        paired=comp and r["digit"] > 0.0,
        resolved=direct and shape and coherent and comp,
    )
    return ["crossarm_" + s for s, v in score.items() if v]


def merge(F, b, j, k):
    assert j != k and b not in (j, k) and 0 < j < k
    H = np.delete(F, k, 1)
    H[:, j] += F[:, k]
    t = b - int(b > k)
    assert np.array_equal(F[:, b], H[:, t]) and np.allclose(H.sum(1), 1.0, rtol=0.0, atol=1.0e-8)
    return H, t


def options(z, F, b, Y, ids, active):
    assert z["tag"] == b and Y.shape == (len(F), 0)
    out = {}
    scores = {}
    for r in z["rows"]:
        v = min(r["joint"], r["all"]) + min(r["pulse"], r["digit"])
        for key in decisions(r):
            if key not in scores or v > scores[key]:
                scores[key] = v
                out[key] = merge(F, b, r["j"], r["k"])
    return out
