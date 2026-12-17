"""Account for searching multiple perturbations and protect established tracks.
Development sensitivity study. Scores are approximate log-likelihoods.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def options(v, Y, F, b, ids, q):
    assert Y.shape == (len(q), 5) and b == v["b"] and F.shape[1] == 3
    w = np.minimum(2.0, q)
    x, y, z, u, t = Y.T

    def dice(a, c):
        return 2.0 * (w @ np.minimum(a, c)) / max(1.0e-9, w @ (a + c))

    def support(x):
        return np.minimum(1.0, np.bincount(ids, weights=x * q)).sum()

    a = F[:, b]
    c = F[:, 3 - b]
    r = F[:, 0]
    i = dice(a, x)
    j = dice(c, z)
    frac = (w @ (r * y)) / max(1.0e-8, w @ y)
    cut = np.log(19.0 * max(1, v["search"]))
    prior = cut + np.log(max(1.0, 50.0 / v["length"]))
    good = frac >= 0.5 and min(i, j) >= 0.75
    bright = v["held"] > cut and min(v["sep1"], v["sep2"]) >= 0.5
    strong = bright and v["held"] > prior and good
    diffuse = v["spill"] < 0.5
    tests = dict(
        majority=bright and good,
        bright=bright and frac >= 0.5,
        paired=bright and min(i, j) >= 0.8,
        protected=strong,
        compact=strong and diffuse,
        agreement=bright and good and diffuse,
        search=bright and v["gain2"] > cut and min(i, j) >= 0.75 and diffuse,
        clock=strong and v["clock"] >= 0.0,
        short=bright and min(i, j) >= 0.8 and diffuse,
    )
    result = {}
    # Recover only light that was available to another track. Keep the
    # original columns when enough charge remains to explain the third.
    for kind, d, remove in [
        ("new", r * y, False),
        ("attach", np.minimum(r, y), False),
        (
            "excess",
            (1.0 - a) * np.divide(y, 1.0 - x, out=np.zeros_like(y), where=x < 1.0 - 1.0e-9),
            True,
        ),
    ]:
        if support(d) < minimum_pmts() or len(np.unique(ids[d > 1.0e-10])) < minimum_pmts():
            continue
        G = np.column_stack((F, d))
        if remove:
            G[:, 3 - b] = np.minimum(c, np.maximum(0.0, 1.0 - a - d))
        G[:, 0] = np.maximum(0.0, 1.0 - a - G[:, 3 - b] - d)
        if support(G[:, 3 - b]) < minimum_pmts():
            continue
        assert np.array_equal(G[:, b], a) and np.max(abs(G.sum(1) - 1.0)) < 1.0e-8
        for name, ok in tests.items():
            if ok:
                result["proof_" + kind + "_" + name] = (G, b)
    return dict(purity=frac, agree1=i, agree2=j, threshold=cut, prior=prior), result
