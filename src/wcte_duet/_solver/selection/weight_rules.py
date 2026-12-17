"""Measured-only reassignment of incoming light. Column zero absorbs the
complement. Existing secondary columns stay exactly as observed."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def options(r, F, b, Y, ids):
    assert (b or 0) == r["b"] and F.shape[1] == r["m"] + 1
    f, d, h, q = Y.T
    assert np.all((f >= -1.0e-8) & (f <= F[:, 0] + 1.0e-8)) and np.all(
        (Y[:, 1:] >= 0.0) & (Y[:, 1:] <= 1.0)
    )
    A = F.copy() if b else np.column_stack([F, np.zeros(len(f))])
    t = b or F.shape[1]
    old = A[:, t].copy()
    v = old + f
    out = {}

    def use(name, z):
        if len(np.unique(ids[z > 1.0e-10])) < minimum_pmts():
            return
        B = A.copy()
        B[:, t] = z
        B[:, 0] = F[:, 0] + (old - z)
        assert B.min() > -1.0e-8 and np.max(abs(B.sum(axis=1) - 1.0)) < 1.0e-8
        out["weight_" + name] = (B, t)

    if r["added"]:
        use("union", v)
        if r["weights"]:
            use("beam", f + d * old)
            use("near", f + h * old)
            use("light", f + q * old)
            use("halo", v * h)
            use("wide", f + np.maximum(h, q) * old)
        else:
            for k in ["beam", "near", "light", "halo", "wide"]:
                use(k, v)
    if not r["weights"]:
        return out
    credible = (
        r["robust"] > np.log(19.0)
        and r["entry"] > 0.0
        and r["longer"] > 0.0
        and r["angle"] < 6.0
        and r["pull"] < 2.0
        and r["timing"] < 4.0
        and r["near"] > 0.5
    )
    if credible:
        use("direct_all", v * d)
        use("halo_all", v * h)
        use("either_all", v * np.maximum(q, h))
        # Keep old and new shares near a finite track. Return only the
        # component jointly disfavoured by local and absolute profiles.
        use("absent_all", v * (1.0 - (1.0 - h) * (1.0 - q)))
        grey = np.maximum(0.0, F[:, 0] - f)
        use("balance_all", np.minimum(v + grey, np.maximum(v * h, (v + grey) * q)))
    return out
