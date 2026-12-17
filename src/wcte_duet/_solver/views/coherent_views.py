"""Optional first-aware optical continuity views. Keep all original reconstructions.
No beam momentum, event identity, or simulation truth enters the selections.
"""

import numpy as np
from ..beam.beam_balance import apply as transfer
from ..tracks.continuation_test import join
from ..tracks.ordered_choice import apply as partition
from ..tracks.lever_arms import plans as proposal
from ..selection.causal_rule import branches
from .incident_view import estimate_column

NAMES = ("sampled", "continuous", "decay_review")


def revision(
    beam, q, ids, F, b, inc, raw_inc, raw_first, links, W, *, echo=None, proton=None, pion=None
):
    result = dict.fromkeys(NAMES, (F, b))
    notes = {}
    if not b or beam == "muon":
        return result, notes
    if echo:
        a, y = echo
        room = np.minimum(np.maximum(0.0, inc[:, 0]), np.maximum(0.0, raw_inc[:, 0]))
        change = branches(a, y, q, F[:, b], room)["diffuse_limited"] * (q < 1.5)
        if np.any(change):
            F = transfer(F, b, change)
            notes["return_pe"] = float(q @ change)
    if beam == "proton" and proton:
        a, Y = proton
        if "resolved_two_p" in proposal(a, beam):
            from ..tracks.ordered_choice import candidates

            p = candidates(a, beam)["resolved"]
            V = partition(F, b, Y, raw_inc[:, raw_first], p, ids)
            if V.shape[1] > F.shape[1]:
                notes.update(
                    added=int(p["order"]), first_depth=float(p["early"]), directions=p["jumps"]
                )
                F = V
    result = dict.fromkeys(NAMES, (F, b))
    if beam == "pion" and pion:
        m, X = pion
        name = max(m["models"], key=lambda z: m["models"][z]["score"])
        col = m["right"]
        tag = (
            next(
                (j for j in range(1, F.shape[1]) if j != b and np.array_equal(F[:, j], W[:, col])),
                None,
            )
            if col < W.shape[1]
            else None
        )
        linked = any(a["j"] == col and a["immediate"] and a["path"] for a in links)
        if tag and linked and m["models"][name]["score"] > m["ambient"] + np.log(19.0):
            notes.update(continuation=name, source_column=int(tag))
            if name == "smooth":
                both = join(F, b, tag)
                result["continuous"] = result["decay_review"] = both
            elif name == "decay":
                result["decay_review"] = join(F, b, tag, grey=True)
    return result, notes


def interpret(out, beam, times):
    from ..light.causal_returns import measure as returns
    from ..tracks.path_duel import measure as turns
    from ..tracks.ordered_scatter import measure as scatter

    Z = out["diagnostics"]["base"]
    W = Z["baseline"]
    g = Z["groups"]
    base = out["views"]["profiled_count"]
    inc = out["views"]["inclusive"]
    F = base["groups"]["fractions"]
    b = base["beam_column"]
    allow = bool(b and beam != "muon" and not out["velocity_split"])
    a = returns(Z, beam, times) if allow else None
    h = scatter(Z, beam, times) if allow and beam == "proton" else None
    out["diagnostics"]["ordered_beam"] = h
    p = turns(Z, beam, times) if allow and beam == "pion" else None
    results, notes = revision(
        beam,
        g["charges"],
        g["pmt_ids"],
        F,
        b,
        inc["groups"]["fractions"],
        g["fractions"],
        Z["beam_column"],
        Z["secondary_evidence"],
        W["groups"]["fractions"],
        echo=a,
        proton=h,
        pion=p,
    )
    views = {}
    for name, (Q, k) in results.items():
        assert (
            np.isfinite(Q).all()
            and Q.min(initial=0.0) >= -1.0e-9
            and np.allclose(Q.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
        )
        v = dict(
            base["groups"],
            fractions=Q,
            shared_charge_pe=Q * g["charges"][:, None],
            hard_labels=Q.argmax(1),
        )
        views[name] = dict(
            groups=v, beam_column=k, count=Q.shape[1] - 1, incident=estimate_column(v, k)
        )
    return views, notes


def apply_stage(out, sp, times_ns) -> None:

    out["coherent"], out["continuity_info"] = interpret(out, sp, times_ns)
