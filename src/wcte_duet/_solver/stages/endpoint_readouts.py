"""Experimental secondary rescue. Only the charge views are augmented.
The direction and its indices continue to reference the original view.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..views.network_view import select
from ..beam.beam_balance import apply as transfer
from ..views.incident_view import estimate_column
from ..light.residue_projection import flags

NAMES = ("protected_open", "protected_miss", "protected_moving")


def add_groups(data, axes, views):
    """All three alternatives start with the protected readout."""
    base = views["protected"]
    if not axes or not axes[0]:
        return dict.fromkeys(NAMES, base)
    W = data["base"]["baseline"]
    g = W["groups"]
    b = W["beam_column"]
    F = g["fractions"]
    tests, photons = data["tests"]
    rows = list(zip(data["base"]["secondary_evidence"], data["local"], data["checks"], strict=True))
    keep = {
        s["j"]: flags(s, u, c, v, photons)["protectM"]
        for (s, u, c), v in zip(rows, tests if photons else [None] * len(rows), strict=True)
    }
    covered = set()
    if photons and photons["score"] > 0 and photons["min_area"] >= minimum_pmts():
        covered = {x["j"] for x in tests if x["smooth"] > 0.5}
    candidates = [
        x
        for x in axes[0]
        if x["pitch"] >= 1.0 and x["sites"] >= minimum_pmts() and x["gain"] > x["scan"]
    ]
    reliable = [
        x
        for x in candidates
        if x["odds"] > x["scan"]
        and x["owned"] > 0.5
        and 0.5 < x["observed"] / max(x["expected"], 1.0e-8) < 2.0
        and x["j"] not in covered
    ]

    def rescue(pool):
        if not pool:
            return base
        j = max(pool, key=lambda v: v["odds"])["j"]
        if keep[j]:
            return base
        mask = keep.copy()
        mask[j] = True
        A, t = select(F, b, mask)
        changes = data.get("balance")
        if changes:
            dx = changes[1][:, changes[0]["modes"].index("arrival")]
            if np.any(dx):
                A = transfer(A, t, dx)
        h = dict(
            g, fractions=A, shared_charge_pe=A * g["charges"][:, None], hard_labels=A.argmax(1)
        )
        assert np.array_equal(A[:, t], base["groups"]["fractions"][:, base["beam_column"]])
        assert A.shape[1] - 1 == base["count"] + 1
        return dict(
            groups=h,
            count=A.shape[1] - 1,
            beam_column=t,
            incident=estimate_column(h, t),
            restored_column=sorted([b] + [n for n, live in mask.items() if live]).index(j) + 1,
        )

    moving = rescue(reliable)
    return dict(
        protected_open=rescue(candidates),
        protected_moving=moving,
        protected_miss=(base if any(keep.values()) else moving),
    )


def apply_stage(out) -> None:

    data = out["diagnostics"]
    out["alternates"] = add_groups(data, data.get("secondary_axes"), out["views"])
