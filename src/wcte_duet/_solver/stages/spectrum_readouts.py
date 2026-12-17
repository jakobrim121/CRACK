"""Optical tests for an extra residual cone or a converted photon pair.
Every incoming share, the inclusive partitions and the binary decision
are inherited. The added cone requires an existing in-flight tag.
"""

import numpy as np
from .entrance_readouts import view
from ..beam.unbroken import one_event
from ..light import ripple_cone
from ..selection import tube_rules
from ..selection import fluence_rules
from ..light import surface_test
from ..light import sphere_light
from ..selection import tworays_rules


def changed(F, b, ids, tube, light, pair, free):
    add = None
    if tube:
        opts = tube_rules.options(tube[0], F, b, tube[1], ids)
        add = opts.get("tube_independent")

    def choose(law, packet, case):
        if not packet:
            return None
        return law.choose(packet[0]["rows"]).get(case)

    tests = (
        choose(fluence_rules, light, "fluence_high"),
        choose(tworays_rules, pair, "tworays_distinct"),
        choose(tworays_rules, free, "tworays_displaced"),
    )
    discard = set(k for k in tests if k is not None)
    result = None
    if add is not None and not discard:
        result = add
    if add is None and len(discard) == 1:
        result = tworays_rules.remove(F, b, next(iter(discard)))
    if result is not None:
        G, t = result
        assert t and np.array_equal(G[:, t], F[:, b])
        assert np.max(abs(G.sum(1) - 1.0)) < 1.0e-8 and G.min() > -1.0e-8
    return result, dict(cone=add is not None, remove=tests)


def inspect(out, sp, times):
    selected = out["flux"]
    b = selected["beam_column"]
    n = selected["count"]
    if (
        sp == "muon"
        or not b
        or n < 1
        or n > 4
        or out["time_choice"]["changed"]
        or out["boundary_change"]
    ):
        return selected, None
    g = selected["groups"]
    F = g["fractions"]
    Z = out["diagnostics"]["base"]
    args = (Z, sp, times, F, b)
    tube = light = pair = free = None
    with one_event():
        if n <= 2 and not out["extra_cone"] and out["flux_tag"]["supported"]:
            tube = ripple_cone.measure_tubes(*args)
        if n >= 2:
            light = surface_test.measure(*args)
            pair = sphere_light.measure(*args)
            free = sphere_light.measure_shared(*args)
    delta, note = changed(F, b, g["pmt_ids"], tube, light, pair, free)
    return (view(g, *delta) if delta is not None else selected), note


def apply_stage(out, sp, times_ns, automatic) -> None:
    result, note = inspect(out, sp, times_ns) if automatic else (out["flux"], None)
    out.update(spectrum=result, spectrum_change=result["count"] - out["flux"]["count"])
    out["diagnostics"]["spectrum"] = note
