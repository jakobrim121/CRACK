"""Trajectory comparisons for in-flight tags and separate beam charge.
No reference energy, history, event label, or detector truth is used.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks.motion_choices import binary, hypotheses, combine
from ..views.incident_view import estimate_column


def decide(beam, base, W, links, old, prev, trajectory, pion):
    tag = binary(beam, old, trajectory and trajectory[0], pion and pion[0])
    if beam == "muon":
        return tag, base.copy(), None
    g = base["groups"]
    H = g["fractions"]
    b = base["beam_column"]
    candidates = hypotheses(
        beam, H, b, W, links, g["charges"], g["pmt_ids"], tag, prev, trajectory, pion
    )
    selected = combine(candidates).get("conditional_with_simple")
    if not selected:
        return tag, base.copy(), None
    F, t = selected
    assert (
        np.isfinite(F).all()
        and F.min(initial=0.0) >= -1.0e-9
        and np.allclose(F.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
    )
    assert abs(F.shape[1] - H.shape[1]) == 1
    assert all(len(np.unique(g["pmt_ids"][f > 1.0e-10])) >= minimum_pmts() for f in F[:, 1:].T)
    added = F.shape[1] > H.shape[1]
    if added:
        a = trajectory[0]
        assert np.allclose(H[:, b], F[:, t] + F[:, -1], atol=1.0e-9, rtol=0.0)
        note = dict(
            kind="split",
            depth_cm=float(a["depth"]),
            turn_deg=float(a["angle"]),
            vertex_cm=a["vertex"],
            pitch=float(a["pitch"]),
            to_wall_cm=float(a["wall"]),
        )
    else:
        assert beam == "pion" and np.array_equal(F[:, t], H[:, b])
        note = dict(kind="decay")
    y = dict(g, fractions=F, shared_charge_pe=F * g["charges"][:, None], hard_labels=F.argmax(1))
    return (
        tag,
        dict(groups=y, beam_column=t, count=F.shape[1] - 1, incident=estimate_column(y, t)),
        note,
    )


def apply_stage(out, sp, times_ns) -> None:
    from .pulse_readouts import interpret
    from ..beam.through_track import measure as outside
    from ..tracks.path_duel import measure as inside
    from ..tracks.natural_jump import measure as natural

    out["forward"], out["forward_turn"] = interpret(out, sp, times_ns)
    base = out["forward"]
    old = out["inflight"]
    Z = out["diagnostics"]["base"]
    W = Z["baseline"]["groups"]["fractions"]
    v = u = None
    if old:
        if not old["strict"] or not old["supported"] or base["count"] == 1:
            v = natural(Z, sp, times_ns)
        if sp == "pion" and (not old["strict"] or not old["supported"]):
            u = outside(Z, sp, times_ns) or inside(Z, sp, times_ns)
    out["trajectory_tag"], out["trajectory"], out["trajectory_change"] = decide(
        sp, base, W, Z["secondary_evidence"], old, out["flight"], v, u
    )
    out["diagnostics"].update(natural_trial=v, continuation_trial=u)
