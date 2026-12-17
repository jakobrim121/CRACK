"""Duet II. Read out the hadron history (focus) and all rings (full).
Return all previous partitions, geometry and interaction indicators. Use
one call per process at a time, like the parent implementation.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks import coincident_track
from ..tracks import relay_track
from ..tracks import sight_path
from ..tracks import crossarm
from ..light import arm_light
from ..light import sphere_light
from ..light import ripple_cone
from ..light import radial_atlas
from ..selection import duet_rules
from .entrance_readouts import view


def previous(out, sp, times):
    prior = out["interleave"]
    b = prior["beam_column"]
    m = prior["count"]
    if sp == "muon" or out["time_choice"]["changed"] or not b or m < 2:
        return prior, None, {}
    g = prior["groups"]
    ids = g["pmt_ids"]
    F = g["fractions"]
    Z = out["diagnostics"]["base"]
    active = out["flux_tag"]["supported"]
    I = out["views"]["inclusive"]["groups"]["fractions"]
    assert len(I) == len(F) and np.array_equal(ids, Z["groups"]["pmt_ids"])
    args = (Z, sp, times, F, b)
    data = {}

    def compatible(key):
        a = out[key]
        return a["beam_column"] == b and np.array_equal(a["groups"]["fractions"], F)

    def put(key, res):
        if res:
            r, Y = res
            data[key] = r, (np.empty((len(ids), 0)) if Y is None else Y)

    if m == 2 and compatible("incidence"):
        diag = out["diagnostics"]["interleave"]
        if "depth" in diag:
            if diag["depth"]:
                put("depth", (diag["depth"], None))
        else:
            put("depth", coincident_track.measure(*args))
    if m >= 3:
        put("crossarm", crossarm.measure(*args))
        if compatible("flux"):
            put("sphere", sphere_light.measure(*args))
            put("common", sphere_light.measure_shared(*args))
    put("light", arm_light.measure(*args))
    if active:
        put("relay", relay_track.measure(*args, I))
        if m == 3 and compatible("spectrum"):
            early = duet_rules.collect(F, b, ids, sp, active, data)
            if early.get("strong_paths") and not any(
                k in early
                for k in (
                    "relay_clear",
                    "sphere_pair",
                    "common_pair",
                    "sphere_local",
                    "common_local",
                )
            ):
                put("ripple", ripple_cone.measure(*args))
                put("radial", radial_atlas.measure(*args))
        put("sight", sight_path.measure(*args))
    P = duet_rules.collect(F, b, ids, sp, active, data)
    decision = duet_rules.decide(P, F, b, first="nominal", second="nominal", spectrum="sight")
    diagnostics = {k: v[0] for k, v in data.items()}
    if not decision:
        return prior, None, diagnostics
    (H, t), label = decision
    assert t and (label == "beam" or np.array_equal(H[:, t], F[:, b]))
    assert all(len(np.unique(ids[y > 1.0e-10])) >= minimum_pmts() for y in H[:, 1:].T)
    return view(g, H, t), label, diagnostics


from contextlib import contextmanager
from copy import deepcopy
from .fastpost_readouts import bits
from ..light import surface_test
from ..beam import entry_weight


@contextmanager
def reuse():
    # This cache lives for one event. Key all varying geometric and optical
    # inputs exactly. Restore every module even if fitting fails.
    old = []
    store = {}
    entry = []

    def bind(m, key, f):
        old.append((m, key, getattr(m, key)))
        setattr(m, key, f)

    origin = relay_track.vertices

    def vertices(Z, beam, cut, ids, F, b, q, ix, known, p, n, K):
        guess = Z.get("candidate") or Z.get("first_vertex")
        point = guess["vertex_cm"] if guess else cut["xyz"]
        k = (
            "v",
            beam,
            b,
            id(K),
            tuple(
                bits(x)
                for x in (
                    point,
                    cut["xyz"],
                    cut["length"],
                    cut["tangent"],
                    cut["rg"],
                    ids,
                    F,
                    q,
                    ix,
                    known,
                    p,
                    n,
                )
            ),
        )
        if k not in store:
            store[k] = deepcopy(origin(Z, beam, cut, ids, F, b, q, ix, known, p, n, K))
        return deepcopy(store[k])

    def memo(f):
        def cached(Z, sp, times, F, b):
            g = Z["groups"]
            v = Z.get("candidate") or Z.get("first_vertex")
            k = (
                f,
                sp,
                b,
                id(Z),
                tuple(
                    bits(x)
                    for x in (
                        times,
                        F,
                        g["pmt_ids"],
                        g["input_indices"],
                        g["charges"],
                        v["vertex_cm"] if v else [],
                    )
                ),
            )
            if k not in store:
                store[k] = deepcopy(f(Z, sp, times, F, b))
            return deepcopy(store[k])

        return cached

    probe = entry_weight.measure

    def entrance(*a):
        x = probe(*a)
        entry.append(x)
        return x

    try:
        for m in (relay_track, sight_path, crossarm, arm_light):
            assert m.vertices is origin and m.origin_fit is surface_test.fit
            bind(m, "vertices", vertices)
            bind(m, "origin_fit", sphere_light.track)
        bind(surface_test, "fit", sphere_light.track)
        for name in ("measure", "measure_shared"):
            bind(sphere_light, name, memo(getattr(sphere_light, name)))
        bind(entry_weight, "measure", entrance)
        yield entry
    finally:
        for m, key, f in reversed(old):
            setattr(m, key, f)
