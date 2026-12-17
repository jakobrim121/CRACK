"""Compare two nominal groups as a single finite radiator. Do not transfer
light from unassigned or unrelated columns. Test both retags and genuine
merges. Only retain a new split with measured support for both arms.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def decisions(r):
    level = np.log(19.0)
    compact = (
        r["shape"] > 0.75 and r["coverage"] > 0.75 and r["capture"] > 0.5 and r["missing"] < 2.0
    )
    path = (
        compact
        and r["entry0"] < 6.0
        and r["dir0"] < 6.0
        and abs(r["delay"]) < 1.0
        and r["rms"] < 2.0
    )
    preferred = r["bf"] < 0.0 and r["local_bf"] < 0.0
    secure = preferred and max(r["fixed"], r["peak"]) < 0.0
    both = preferred and r["original_bf"] < 0.0

    shared = min(r["start1"], r["start2"]) > 0.15 * r["start_all"]
    overlap = r["start2"] > 0.15 * r["start_all"]
    short = r["inside"] < 2.0 * 7.9883
    strong = max(r["bf"], r["local_bf"]) < -level
    over = r["pe_held"] <= 0.0 and r["area_held"] <= 0.0
    weak = preferred and max(r["original_bf"], r["original_cut"]) < level
    if not path:
        return {}
    return dict(
        smooth=preferred,
        strict=secure,
        double=both,
        strong=strong,
        brief=short and preferred,
        joint=short and both,
        strongest=strong and both,
        overlap=overlap and preferred,
        boundary=overlap and both,
        common=shared and preferred,
        uncertain=weak and overlap,
        shared=weak and shared,
        entry=shared and both,
        mixed=secure and shared,
        conclusive=strong and over,
        aligned=weak and r["aligned"] < 0.8,
        divergent=preferred and r["aligned"] < 0.75,
        tilt=preferred and r["turn"] < 2.0,
        nearby=weak and r["original_cut"] < 0.0 and short,
        compatible=preferred and over and r["original_cut"] < 0.0,
    )


def options(z, F, b, Y, ids, active):
    assert z["tag"] == b
    chosen = {}
    out = {}
    for i, r in enumerate(z["rows"]):
        j = r["j"]
        assert j != b
        a = r["shape"] * r["coverage"] * r["capture"]
        for name, ok in decisions(r).items():
            if ok:
                chosen[name] = max(chosen.get(name, (-np.inf, -1)), (a, i))
        if (
            r["bf"] > np.log(19.0)
            and r["margin"] >= 30.0
            and min(r["pre_pass"], r["late_pass"]) > 0.50
            and r["pe_held"] > 0.0
            and r["mass"] > 0.80
            and r["aligned"] > 0.75
        ):
            for k, flag in [
                ("located", True),
                ("revised", not r["in_window"]),
                ("retained", r["in_window"]),
                ("consistent", r["local_bf"] > np.log(19.0)),
            ]:
                if flag:
                    chosen["opt_" + k] = max(chosen.get("opt_" + k, (-np.inf, -1)), (r["bf"], i))
    for name, (_, i) in chosen.items():
        r = z["rows"][i]
        j = r["j"]
        x = F[:, b] + F[:, j]
        if name.startswith("opt_"):
            front, signal, peak = Y[:, 3 * i : 3 * i + 3].T
            assert np.max(front - x) < 1.0e-8
            G = F.copy()
            G[:, b] = 0.5 * (F[:, b] + front)
            G[:, j] = np.maximum(0.0, x - G[:, b])
            if min(len(np.unique(ids[u > 1.0e-10])) for u in [G[:, b], G[:, j]]) >= minimum_pmts():
                out[name] = G, b
            continue
        G = F.copy()
        G[:, b] = x
        H = np.delete(G, j, axis=1)
        out["join_" + name] = H, b - int(b > j)
        if r["right"] > r["left"]:
            out["tag_" + name] = F, j
    return out
