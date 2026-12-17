"""Combine a secondary continuation, residual cones and duplicate tests.
All decisions are conditional on measured assignments and light. A gamma
interpretation can remove a hadron only in the pure readout.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .fork_rules import collect as base
from ..tracks.arm_spread import grow


def pion(z, F, b, Y, ids):
    table = {}
    for i, r in enumerate(z["rows"]):
        if (
            r["sp"] != "pion"
            or r["alt"] <= np.log(19.0)
            or r["consistency"] <= 0.0
            or r["whole"] <= 0.0
        ):
            continue
        if (
            r["min_pull"] < -3.0
            or r["max_pull"] > 3.0
            or r["delay"] > 1.0
            or r["rms"] > 2.0
            or r["prob"] < 0.95
        ):
            continue
        j = r["j"]
        if (
            min(len(np.unique(ids[x > 1.0e-10])) for x in (Y[:, i], F[:, j] - Y[:, i]))
            < minimum_pmts()
        ):
            continue
        wide = r["turn"] > 7.0
        distinct = r["pitch"] >= 1.5
        independent = r["held"] > 0.0
        for name, v in dict(
            wide=wide,
            resolved=distinct,
            either=wide or distinct,
            narrow=independent and (wide or distinct),
            secure=wide and distinct and independent,
            both=distinct and independent,
            all=independent,
        ).items():
            if v:
                table.setdefault("pion_" + name, []).append((j, i))
    out = {}
    for key, items in table.items():
        G = F.copy()
        extra = []
        for j, i in items:
            assert j != b
            extra.append(F[:, j] - Y[:, i])
            G[:, j] = Y[:, i]
        out[key] = np.column_stack([G, *extra]), b
    return out


def collect(F, b, ids, sp, active, data):
    P = base(F, b, ids, sp, active, data)
    if active and sp == "pion" and "recross" in data:
        z, Y = data["recross"]
        P.update(pion(z, F, b, Y, ids))
    if "light" in data:
        z, Y = data["light"]
        J = [r["j"] for r in z["rows"]]
        Q = Y[:, ::4] * Y[:, 3::4]
        P["recover"] = grow(F, b, J, Q)
        if len(J) + 2 == F.shape[1]:
            cov = min(r["coverage"] for r in z["rows"])
            amount = min(r["light"] / max(0.01, r["total"]) for r in z["rows"])
            P["strong_paths"] = cov > 0.5 and amount > 0.5
            P["visible_paths"] = cov > 0.5
            P["energy_paths"] = amount > 0.5
            P["some_paths"] = cov > 0.5 or amount > 0.5
    return P


def decide(
    P,
    F,
    b,
    first="held",
    second="direct",
    pi="none",
    usepi=False,
    late="clear",
    early="both",
    grids=True,
    guard="",
    veto=False,
    limit=False,
    prefer=False,
    drop="local",
    joint="simple",
    recover=True,
):
    m = F.shape[1] - 1
    if m < 2:
        return
    mode = first if m == 2 else second
    if pi != "none" and (usepi or m >= 3) and "pion_" + pi in P:
        mode = "pion_" + pi
    kink = P.get(mode)
    trial = "relay_" + (late if m >= 3 else early)
    cone = P.get(trial)
    if m >= 3:
        for key in ("sphere_" + drop, "common_" + drop):
            if key in P:
                return P[key], key
        uncertain = guard and not P.get(guard + "_paths", False)
        disputed = veto and ("sphere_pair" in P or "common_pair" in P)
        if not cone and not disputed:
            for key in ("ripple_sparse", "radial_sparse" if grids else "radial_multi"):
                if not uncertain and key in P:
                    cone = P[key]
                    trial = key
                    break
        if limit and (disputed or uncertain):
            if "relay_held" not in P:
                cone = None
            if not ("strict" in P or "pion_secure" in P):
                kink = None
        name = "crossarm_" + joint
        join = P.get(name)
        if join:
            independent = bool(kink or cone)
            if prefer and independent:
                pass
            elif prefer == "protect" and "crossarm_spread" not in P and "crossarm_track" not in P:
                pass
            else:
                return join, name
    if not kink and not cone:
        if recover and "recover" in P:
            return P["recover"], "fill"
        return
    if not kink:
        return cone, trial
    if not cone:
        return kink, mode
    G, t = kink
    R, u = cone
    assert t == u == b and np.array_equal(R[:, 1 : F.shape[1]], F[:, 1:])
    H = np.column_stack([G, R[:, F.shape[1] :]])
    H[:, 0] = R[:, 0]
    assert np.allclose(H.sum(1), 1.0, atol=1.0e-8, rtol=0.0) and H.min() >= -1.0e-9
    return (H, b), mode + "+" + trial
