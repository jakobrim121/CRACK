"""T diagnostics. Allocate within the measured incoming field only when eligible."""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks.turn_precision import evaluate


def test(F, b, ids, q, raw, tag, partition, info, beam):
    c = info.get("split")
    if not c or not b or c != tag:
        return
    props = [j for j in info["joined"] if j.get("used")]
    if len(props) != 1 or not props[0]["beam"]:
        return
    u = props[0]
    if u["score"] >= 1.0 or u["score"] < 0.5:
        return
    orig = raw[:, c]
    s0 = partition[:, c]
    s1 = partition[:, c + 1]
    if not np.allclose(orig, s0 + s1, atol=1.0e-9, rtol=0.0):
        return
    # Exclude tags which already contain another grouped finite source.
    if not np.allclose(
        (np.minimum(q, 2.0) @ np.minimum(F[:, b], orig))
        / max(1.0e-14, np.minimum(q, 2.0) @ F[:, b]),
        1.0,
        atol=0.05,
        rtol=0.0,
    ):
        return
    left = F[:, b] * np.clip(
        np.divide(s0, orig, out=np.ones(len(q)), where=orig > 1.0e-12), 0.0, 1.0
    )
    right = F[:, b] - left
    if min(len(np.unique(ids[x > 1.0e-10])) for x in (left, right)) < minimum_pmts():
        return
    # Preserve every original index. The additional column follows all previous sources.
    Z = np.column_stack((F, right))
    Z[:, b] = left
    edge = dict(
        u,
        left=b,
        right=F.shape[1],
        port_cm=float(np.linalg.norm(np.asarray(u["vertex_cm"]) - [0.0, -42.476249695, -134.8763])),
    )
    checks = evaluate(
        dict(beam_column=b, turns=[edge], groups=dict(fractions=Z, pmt_ids=ids, charges=q)), beam
    )
    if len(checks) != 1:
        return
    h = checks[0]
    sig = np.sqrt(h["radius2"])
    strong = not h["continuous"] or h["radius2"] >= 2.0 * np.log(20.0)
    crit = dict(
        halfT=True,
        strongT=strong,
        stableT=strong and u["score"] * (1.0 - 1.0 / max(sig, 1.0e-10)) >= 0.5,
        brightT=min(u["expected"]) >= 60.0,
        doubleT=min(u["expected"]) >= 30.0,
        upperT=u["score"] >= 0.75,
    )
    return Z, dict(
        score=u["score"],
        angle=u["angle_deg"],
        nmin=min(u["expected"]),
        wall=u["L_in_cm"],
        depth=edge["port_cm"],
        significance=float(sig),
        tests={k: bool(x) for k, x in crit.items()},
    )
