"""Admit an extra terminal cone from the unassigned light only.
Existing beam and secondary memberships are bitwise preserved.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def options(v, Y, F, b, ids, q):
    assert b == v["b"] and b + v["j"] == 3 and Y.shape == (len(q), 2) and F.shape[1] == 3
    assert np.min(Y) >= 0.0 and np.max(Y - F[:, 0, None]) < 1.0e-9
    cut = np.log(19.0)
    out = {}
    support = v["heldlight"] >= 10.0
    separation = v["separation"] >= 1.0
    clean = v["held"] > 0.0 and v["edge"] > 0.0 and v["turnheld"] > 0.0
    signed = abs(v["timed"]) < 2.5 and v["clock"] < 4.0
    scores = min(v["held"], v["edge"], v["turnheld"])
    ok = dict(
        raw=v["need"] > 0.0,
        stable=v["stable"] > cut,
        track=v["held"] > 0.0,
        clean=clean,
        geometry=clean and separation,
        arrival=clean and signed,
        bright=clean and support and v["sites"] >= 30.0,
        robust=clean and support and signed and separation,
        strict=scores > cut and separation,
        strong=scores > cut and signed and v["sites"] >= 30.0,
        late=clean and v["source"] == "second",
        compact=clean and v["support"] > 0.5 and separation,
        elastic=clean and v["parent"] == v["sp"] and v["fraction"] > 0.9
        if "fraction" in v
        else clean and v["ko"] > 0.95 * v["limit"] and v["parent"] == v["sp"],
    )
    for mode, a in [("shared", Y[:, 0]), ("single", Y[:, 1])]:
        if (
            len(np.unique(ids[a > 1.0e-10])) < minimum_pmts()
            or np.minimum(1.0, np.bincount(ids, weights=a * q)).sum() < minimum_pmts()
        ):
            continue
        G = np.column_stack([F, a])
        G[:, 0] = np.maximum(0.0, F[:, 0] - a)
        assert np.array_equal(F[:, b], G[:, b]) and np.allclose(G.sum(1), 1.0, atol=1.0e-9)
        for k, test in ok.items():
            if test:
                out["sweep_" + mode + "_" + k] = (G, b)
    return dict(joint=clean, duration=signed), out
