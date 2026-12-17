"""Evaluate all W columns even when an earlier hadron projection omitted them.
Support is computed from other PMTs. Preserve both the W primary and inclusive light.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .network_view import diagnose as survey, select, neighbors, water


def evidence(W, beam, times):
    if beam == "muon" or not W["beam_column"] or W["count"] < 2:
        return []
    g = W["groups"]
    G = g["fractions"]
    b = W["beam_column"]
    q = g["charges"]
    ids = g["pmt_ids"]
    ix = water(beam)[2][ids]
    rows = survey(
        dict(W, hadron_readout=dict(W, applied="split" if W["split"] else None)), beam, times
    )
    K = neighbors(beam)
    n = K.shape[0]
    field = np.zeros((n, G.shape[1]))
    np.add.at(field, ix, np.minimum(2.0, q[:, None]) * G)
    # Also count the beam when asking if a compact patch is independently visible.
    nonbeam = field.sum(1) - field[:, b]
    alllight = field.sum(1)
    X = W["hadron_readout"]
    xf = X["groups"]["fractions"]
    xb = X["beam_column"]
    for r in rows:
        j = r["j"]
        u = field[:, j]
        sig = K @ u
        null = K @ np.maximum(0.0, nonbeam - u)
        foreground = K @ np.maximum(0.0, alllight - u)

        def counts(bg):
            p = sig / np.maximum(1.0e-15, sig + bg)
            exposed = np.maximum(0.0, sig - bg) / np.maximum(1.0e-15, sig)
            # Test expected occupancy, also counting weak contributors with
            # fractional ownership. The receiver itself is never in its reference.
            occupied = 1.0 - np.exp(-u)
            return dict(
                sites=int(np.sum((u > 1.0e-10) & (p > 0.5))),
                clean=float(exposed @ occupied),
                support=float(p @ occupied),
                distinct=int((u > 1.0e-10).sum()),
            )

        t = counts(null)
        a = counts(foreground)
        full = any(k != xb and np.array_equal(xf[:, k], G[:, j]) for k in range(1, xf.shape[1]))
        # Treat the spatially predicted rates as Poisson means. A positive
        # gain means one compact field beats equal-fluence surrounding light.
        scale = 1.0 / n
        ll = float(u @ np.log((sig + scale) / (null + scale)))
        r.update(
            **t,
            all_clean=a["clean"],
            all_sites=a["sites"],
            all_support=a["support"],
            local_gain=ll,
            from_X=bool(full),
        )
    return rows


def rules(z):
    path = z["path"]
    direct = z["h"] > z["e"]
    ind = z["coherence"] > z["around"]
    orig = z["from_X"]
    return dict(
        openC=path or direct or ind,
        domC=path or ind,
        photonsC=path or z["clean"] >= minimum_pmts(),
        cleanC=path or direct or z["clean"] >= minimum_pmts(),
        containedC=path or z["all_clean"] >= minimum_pmts(),
        fullC=path or direct or z["all_clean"] >= minimum_pmts(),
        lightC=path or direct or z["local_gain"] > 0,
        restoreC=path or (orig and (direct or ind)) or (ind and direct),
        finiteC=path or (orig and (direct or ind)) or z["all_clean"] >= minimum_pmts(),
        protectC=path or (orig and (direct or ind)) or (ind and z["all_clean"] >= minimum_pmts()),
    )


def apply(G, b, rows, name):
    return select(G, b, {z["j"]: rules(z)[name] for z in rows})
