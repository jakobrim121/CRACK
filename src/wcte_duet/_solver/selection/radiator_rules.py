"""Reject one column only from the pure count. Return its charge to
the unassigned pool. Inclusive groups and the beam column are preserved.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def decisions(r):
    if not r:
        return {}
    t = np.log(19.0)
    src = r["ec"] > 0.5 and r["ep"] > 0.5 and r["es"] >= minimum_pmts() and r["need_held"] > t
    winning = min(r["raw"], r["full"]) > t
    everywhere = min(r["raw_held"], r["full_held"]) > t
    typical = r["shape"] > 0.0
    consistent = r["shape_held"] > 0.0
    # The fitted displacement is relative to the reconstructed vertex.
    # The two rival fits need not have precisely the same axis.
    near = r["cosine"] > np.cos(0.15)
    broad = r["range"] < 36.08 and r["ec"] > 0.75 and r["ep"] > 0.5
    displaced = r["d"] > 7.9883
    allowed = r["energy"] <= r["assumed"] + 139.57039
    both = r["area"] > 0.0 and r["mark"] > 0.0
    held = min(r["area_held"], r["mark_held"]) > 0.0
    local = min(r["inner"], r["local"]) > 0.0
    core = min(r["inner_held"], r["local_held"]) > 0.0
    pure = near and r["ec"] > 0.75 and r["ep"] > 0.75
    focus = everywhere and consistent
    scale = min(r["raw_pull"], r["full_pull"]) >= 2.0
    allsite = focus and core and held
    shared = focus and local and both
    free = r["baseline"] > 0.0
    feasible = focus and allowed
    one = r["groups"] == 2
    adv = r["ec"] > r["hc"] and r["ep"] > r["hp"]
    checks = dict(
        raw=winning,
        shape=winning and typical,
        coherent=everywhere,
        focus=focus,
        local=focus and local,
        area=focus and both,
        inner=focus and core,
        shared=shared,
        site=allsite,
        full=allsite and pure,
        normal=scale and focus,
        tight=scale and allsite,
        physical=feasible,
        energy=feasible and both,
        advantage=focus and adv,
        spread=focus and broad,
        aligned=shared and near,
        free=shared and free,
        obvious=allsite and free and allowed,
        conversion=shared and displaced,
        strong=shared and r["shape_pull"] >= 2.0,
        double=shared and r["m"] == 2,
        alone=shared and one,
        many=shared and not one,
        low=shared and broad,
        compatible=focus and pure,
        narrow=shared and adv and pure,
        sharp=focus and r["d"] > r["shift"] + 7.9883 and near,
        stable=shared and scale,
        far=allsite and displaced,
        unsafe=winning and not allowed,
    )
    rank = min(r["raw_held"], r["full_held"])
    return {"radiator_" + k: rank for k, v in checks.items() if v and src}


def remove(F, b, j):
    assert j > 0 and j != b and b > 0
    G = F.copy()
    G[:, 0] += G[:, j]
    G = np.delete(G, j, axis=1)
    t = b - int(b > j)
    assert (
        np.array_equal(G[:, t], F[:, b])
        and G.min() >= -1.0e-8
        and np.allclose(G.sum(1), 1.0, atol=1.0e-8, rtol=0.0)
    )
    return G, t
