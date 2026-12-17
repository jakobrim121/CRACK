"""Pre-declared measurement-only tests for a speed and direction change.
These are diagnostic alternatives until the count and first-pair checks pass.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def options(z, F, b, Y, ids, active):
    x, y, post, avg, grey = Y.T
    assert z["tag"] == b and np.allclose(x + post, F[:, b])
    assert np.max(y - F[:, 0]) < 1.0e-9 and np.max(grey - F[:, 0]) < 1.0e-9
    cut = np.log(19.0)
    kine = z["margin"] >= 30.0
    ang = z["turn_score"] > cut
    loss = z["loss_score"] > cut and z["over_turn"] > cut
    robust = z["area_held"] > 0.0 and z["pulse_held"] > 0.0
    stable = z["mass"] > 0.80 and z["width"] < 7.9883
    evidence = z["bf"] > cut and z["pe"] > cut and z["pe_held"] > 0.0
    quality = z["core"] > 0.75 and z["miss"] < 2.0 and min(z["clean"], z["nextclean"]) > 0.5
    event = evidence and kine and active
    common = event and quality
    flags = dict(
        any=evidence,
        visible=event,
        core=common,
        energy=event and loss,
        angle=event and ang,
        fast=common and loss,
        clean=common and robust,
        site=common and stable,
        strict=common and stable and robust,
        secure=common and stable and robust and loss,
        turn=common and stable and robust and ang,
        low=common and z["depth"] < 4.0 * 7.9883,
        lead=common and stable and z["depth"] < 4.0 * 7.9883,
        confirmed=common and z["pe_pull"] >= 2.0,
        steep=common and z["turn"] >= 5.0,
        narrow=common and z["turn"] < 5.0,
        core20=common and z["bf"] > 2.0 * cut,
    )
    if not any(flags.values()):
        return {}
    answers = {}
    for prefix, u, v, j, h in [
        ("peak", x, y, "pre_pass", "out_pass"),
        ("mean", avg, grey, "avg_pass", "late_pass"),
    ]:
        if min(z[j], z[h]) < 0.50:
            continue
        late = F[:, b] - u
        if min(len(np.unique(ids[c > 1.0e-10])) for c in (u + v, late)) < minimum_pmts():
            continue
        G = np.column_stack([F, np.maximum(0.0, late)])
        G[:, b] = u + v
        G[:, 0] = np.maximum(0.0, F[:, 0] - v)
        assert np.max(abs(G.sum(1) - 1.0)) < 1.0e-9 and G.min() > -1.0e-9
        for key, ok in flags.items():
            if ok and (
                prefix == "peak"
                or key in ("any", "core", "clean", "strict", "energy", "angle", "secure", "turn")
            ):
                answers[prefix + "_" + key] = (G, b)
    return answers
