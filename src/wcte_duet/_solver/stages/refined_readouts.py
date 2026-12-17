"""Duet II.1 uses the same fitted candidates as II, with two additional
charge corrections. Run only one active event per Python process."""

import numpy as np
from ..tracks import stitch
from ..light import plume
from ..selection import focus_rules
from ..selection import refined_rules
from .focus_readouts import previous, view


def revise(out, sp, times, entry):
    donor = out["duet"]
    allfit = out["views"]["inclusive"]
    if sp == "muon" or out["time_choice"]["changed"]:
        return donor, allfit, {}
    g = donor["groups"]
    H = g["fractions"]
    b = donor["beam_column"]
    I = allfit["groups"]["fractions"]
    t = allfit["beam_column"]
    s = out["spectrum"]
    S = s["groups"]["fractions"]
    a = s["beam_column"]
    Z = out["diagnostics"]["base"]
    ids = g["pmt_ids"]
    q = g["charges"]
    assert np.array_equal(ids, allfit["groups"]["pmt_ids"]) and np.array_equal(
        ids, Z["groups"]["pmt_ids"]
    )
    assert len(entry) <= 1
    st = stitch.measure(Z, sp, times, H, b)
    em = plume.measure(Z, sp, times, H, b, I, t)
    G, j = focus_rules.primary(H, b, S, a, ids, st, entry[0] if entry else None)
    E, u = focus_rules.combined(G, j, I, t, ids, q, em)
    G = refined_rules.beam(G, j, S, a, ids, q, entry[0] if entry else None)
    E = refined_rules.shower(E, u, I, ids, em)
    assert G.shape == H.shape and E.shape == I.shape
    return (
        view(g, G, j) if G is not H or j != b else donor,
        view(allfit["groups"], E, u) if E is not I or u != t else allfit,
        dict(retag=b != j, fulltag=t != u, closed=st and st[0], shower=em and em[0]),
    )


def apply_stage(out, sp, times_ns, automatic, entry) -> None:
    A, k, info = previous(out, sp, times_ns) if automatic else (out["interleave"], None, {})
    out.update(duet=A, duet_change=k)
    D, Q, stage = (
        revise(out, sp, times_ns, entry) if automatic else (A, out["views"]["inclusive"], {})
    )
    out.update(focus=D, full=Q)
    out["diagnostics"].update(duet=info, focus=stage)
