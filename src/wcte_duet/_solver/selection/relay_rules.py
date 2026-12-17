"""Simultaneous additions use disjoint light. Keep all earlier fractions."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def support(r):
    g = lambda key: min(r[key], r["pe_" + key])
    h = lambda key: min(r[key + "_held"], r["pe_" + key + "_held"])
    t = np.log(19.0)
    decided = (
        r["groups"] >= 2
        and r["qualify"] >= 0.95
        and r["modules"] >= 4
        and r["held_sites"] >= 6.0
        and r["sectors"] >= 4
    )
    sampled = r["pitch"] >= 1.0 and r["reuse"] < 0.5 and r["kept"] > 0.5
    timing = abs(r["time"]) < 1.0 and r["rms"] < 2.0
    shape = r["complete"] < 0.55 and r["deviation"] < 0.50
    clean = r["overlap"] < 0.5 and abs(r["pull_pe"]) < 3.0
    light = g("gain") > t + 2.0 * np.log(max(2.0, r["observed"])) and h("gain") > t
    local = r["local"] > t and r["local_held"] > 0.0 and r["local_pull"] > 1.645
    extended = min(h(s) for s in ("cloud", "straight", "tail")) > 0.0
    gamma = h("gamma") > 0.0
    core = h("core") > 0.0
    same = r["sp"] == r["species"]
    attached = not r["primary"] and r["parent_coverage"] > 0.5
    kinematic = r["ko"] <= r["allowed"] and r["allowed"] > 0.0
    usable = decided and sampled and timing and shape
    score = (
        min(h("gain"), r["local_held"])
        + min(0.0, h("core"), h("gamma"))
        + min(0.0, h("cloud"), h("straight"), h("tail"))
    )
    if not usable:
        return {}
    significant = light and local and extended
    solid = significant and gamma
    narrow = h("cloud") > t
    chain = attached and (same or kinematic)
    ring = local and h("gain") > 0.0 and extended
    stable = score > t and r["overlap"] < 0.5
    tests = dict(
        optical=light and local,
        ring=ring,
        extended=significant,
        clean=significant and clean,
        displaced=solid,
        core=significant and core,
        both=solid and core,
        strict=solid and core and clean,
        stable=significant and stable,
        sharp=solid and narrow,
        spread=significant and narrow,
        attached=significant and attached,
        chain=significant and chain,
        secondary=solid and attached,
        related=solid and chain,
        direct=significant and kinematic,
        kinetic=solid and kinematic,
        clear=solid and stable,
        held=solid and stable and core,
        tight=solid and core and chain,
        successive=ring and chain,
        slow=solid and r["op"] < np.degrees(np.arccos(1.0 / 1.344)) - 0.020 * 180.0 / np.pi,
        permissive=local and h("gain") > t,
        primary=solid and core and r["primary"],
        consistent=solid and same and kinematic and clean,
        budget=significant and stable and clean and chain,
    )
    return {"relay_" + k: score for k, v in tests.items() if v}


def options(z, F, b, Y, ids, active):
    if not active:
        return {}
    assert z["tag"] == b and Y.shape == (len(F), len(z["rows"]))
    modes = {}
    for j, r in enumerate(z["rows"]):
        for key, v in support(r).items():
            modes.setdefault(key, []).append((v, j))
    result = {}
    for key, candidates in modes.items():
        cols = []
        grey = F[:, 0].copy()
        for quality, j in sorted(candidates, reverse=True):
            if len(cols) >= 2:
                break
            s = Y[:, j]
            mass = s.sum()
            if mass <= 0.0:
                continue
            new = np.minimum(s, grey)
            if new.sum() < 0.9 * mass or len(np.unique(ids[new > 1.0e-10])) < minimum_pmts():
                continue
            cols.append(new)
            grey -= new
        if not cols:
            continue
        G = np.column_stack([F, *cols])
        G[:, 0] = np.maximum(0.0, grey)
        assert np.array_equal(G[:, 1 : F.shape[1]], F[:, 1:]) and np.allclose(
            G.sum(1), 1.0, atol=1.0e-8, rtol=0.0
        )
        result[key] = G, b
    return result
