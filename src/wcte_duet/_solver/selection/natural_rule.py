"""Distinguish deciding that a departure happened from resolving both arms."""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..decay.two_body_flight import PION, MU, profile


def flags(t, beam):
    if not t or "depth" not in t:
        return {}
    odds = np.log(19.0)
    clean = t["penalized"] > odds
    held = t["held"] > 0.0
    local = t["held_score"] > 0.0
    contrast = min(t["bright"], t["dark"]) > 0.0
    precise = min(t["bright"], t["dark"]) > 1.0
    visible = min(t["support"]) >= minimum_pmts() and t["pull"] >= -2.0
    # A visible pion turn can be due to a muon. Approximate the exact
    # opening-and-turn constraint using the common measured speed here.
    rejected = outside = True
    if beam == "pion":
        b = 1.0 / (1.344 * np.cos(np.deg2rad(t["opening"])))
        p = (PION**2 - MU**2) / (2 * PION)
        limit = np.rad2deg(np.arcsin(min(1.0, p * np.sqrt(max(0.0, 1.0 - b * b)) / (MU * b))))
        outside = t["angle"] > limit
        q = profile(t["opening"], t["opening"], t["angle"], t["depth"], t["wall"])
        rejected = bool(q and q["distance"] > 1.645)
    keep = t["penalized"] > 0.0 and held and contrast
    firm = keep and clean and local
    return dict(
        free=keep,
        coherent=keep and clean,
        visible=keep and visible,
        stable=firm,
        strict=firm and visible and precise,
        distinct=keep and outside,
        kinematic=keep and rejected,
        constrained=keep and clean and outside,
        strong=firm and outside,
        quiet=keep and precise and visible,
        known=keep and t["net"] > odds,
        bright=keep and visible and t["light"] > 0.5 * t["observed"],
        decay=keep and clean and rejected,
    )


def variants(t, beam, F, b, Y, ids, q):
    if not b or F.shape[1] != 2 or Y.shape[1] != 2:
        return {}
    masks = flags(t, beam)
    if not masks.get("visible"):
        return {}
    ext = min(t["depth"], t["length"] - t["depth"]) * np.sin(np.radians(t["opening"]))
    if ext < 7.9883 or t["pitch"] < 0.5:
        return {}
    # Split only the primary and the unassigned column. A conditional
    # view leaves every earlier fractional assignment to grey intact.
    total = Y.sum(1)

    cut = F[:, b] * np.divide(Y[:, 0], total, out=np.ones(len(Y)), where=total > 1.0e-9)
    hold = np.column_stack((F[:, 0], cut, np.maximum(0.0, F[:, b] - cut)))
    direct = np.column_stack((np.maximum(0.0, 1.0 - total), Y))
    safe = np.column_stack(
        (F[:, 0], np.maximum(0.0, F[:, b] - Y[:, 1]), np.minimum(F[:, b], Y[:, 1]))
    )
    out = {}
    for name, G in [("conditional", hold), ("direct", direct), ("preserved", safe)]:

        def support(x):
            return min(
                len(np.unique(ids[x > 1.0e-10])),
                float(np.minimum(1.0, np.bincount(ids, weights=np.maximum(1.0, q) * x)).sum()),
            )

        if min(support(x) for x in G[:, 1:].T) < minimum_pmts():
            continue
        for kind in (
            "free",
            "coherent",
            "distinct",
            "stable",
            "strict",
            "constrained",
            "kinematic",
        ):
            if masks.get(kind):
                out[name + "_" + kind] = G
    return out
