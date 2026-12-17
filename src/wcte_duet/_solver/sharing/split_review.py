"""Optional second readout. Recover proton substructure below one spacing.
The primary optical search and Q grouping are retained verbatim. Use one fit per process.
"""

import numpy as np
from ..fit_scope import replace_attribute


def search(*a, **kw):
    from . import rim_diffusion
    from . import rim_fit

    if kw["incoming_particle"] != "proton":
        return rim_diffusion.fit_hits(*a, **kw), None
    original = rim_fit.reopen
    trial = []

    def review(state, fit, tag, notes):
        opened = original(state, fit, tag, notes)
        if opened is None and any(x["beam"] and 0.5 <= x["score"] < 1.0 for x in notes):
            alts = []
            z = original(state, fit, tag, alts, half_spacing=True)
            if z is not None:
                extra, col = z
                trial.append((extra, dict(split=col, joined=alts), tag))
        return opened

    with replace_attribute(rim_fit, "reopen", review):
        v = rim_diffusion.fit_hits(*a, **kw)
    assert len(trial) <= 1
    return v, trial[0] if trial else None


def alternatives(base, trial, raw, beam):
    """Look for a second readout without changing the Q control."""
    if base["pooled"] or base["turns"] or base["retagged"] or not trial or beam != "proton":
        return
    from ..views.half_view import test

    F = base["groups"]["fractions"]
    b = base["beam_column"]
    Z, info, tag = trial
    value = test(F, b, raw["pmt_ids"], raw["charges"], raw["fractions"], tag, Z, info, beam)
    if not value or not value[1]["tests"]["stableT"]:
        return
    G, stats = value
    return G, b, stats


def from_search(record, trial, times_ns, beam):
    from ..views.mixed_view import finish
    from ..views.decay_view import evaluate_rule
    from ..beam.port_check import check
    from ..views.incident_view import estimate_column

    grouped, details, metadata, raw = record
    M = finish(grouped, details, raw, times_ns, beam)
    M.update(
        # Only a joint shower can propose two arms with a shared emission site.
        joint_shower=details["selected"]["family"].endswith("joint_shower_sites"),
        pre_grouping=raw,
        raw_beam_column=details["primary"]["beam_column"],
        geometry_d=grouped,
        original_record=details["rims"],
        fit_metadata=metadata,
    )
    N = evaluate_rule(M, beam)
    J = check(N, beam, np.asarray(times_ns), "jointQ")
    Q = dict(J, geometry_n=N, retagged=N["beam_column"] != J["beam_column"])
    branch = alternatives(Q, trial, raw, beam)
    groups = Q["groups"]
    b = Q["beam_column"]
    stat = None
    if branch:
        F, b, stat = branch
        groups = dict(
            groups,
            fractions=F,
            hard_labels=F.argmax(1),
            shared_charge_pe=groups["charges"][:, None] * F,
        )
    return dict(
        groups=groups,
        count=groups["fractions"].shape[1] - 1,
        beam_column=b,
        incident=estimate_column(groups, b) if branch else Q["incident"],
        split=stat,
        geometry_q=Q,
        hadronic=Q["hadronic"],
    )
