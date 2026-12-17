"""Alternative segment grouping with independent interaction decisions.
Input is restricted to hit observables and known beam species. Use one fit at a time.
"""

from ..sharing.split_review import search, from_search
from .scatter_selection import first_candidate
from .bridge_turn import statistic, combine
from ..decay.decay_width import decisions


def options(Q, beam):
    if beam != "pion":
        return None
    c = statistic(Q, beam)
    if not c:
        return None
    return dict(**c, choices=decisions(c, Q["tests"][0], first_candidate(Q, beam)))


def revise(V, beam, rule="deepW"):
    if rule not in ("deepW", "edgeW"):
        raise ValueError("Expected deepW or edgeW")
    from ..views.incident_view import estimate_column

    Q = V["geometry_q"]
    option = options(Q, beam)
    applied = bool(option and option["choices"].get(rule))
    result = dict(V, grouping_rule=rule, merged=applied, review=option, proton_v=V)
    if not applied:
        return result
    assert V["split"] is None and not Q["retagged"] and len(Q["turns"]) == 1
    g = V["groups"]
    F, b = combine(g["fractions"], V["beam_column"], option["col"])
    groups = dict(
        g, fractions=F, shared_charge_pe=g["charges"][:, None] * F, hard_labels=F.argmax(1)
    )
    return dict(
        result,
        groups=groups,
        beam_column=b,
        count=F.shape[1] - 1,
        incident=estimate_column(groups, b),
    )


def fit_hits(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    pmt_id_space="wcte",
    event_id=0,
    prompt_window_ns=None,
    rule="deepW",
):
    """Keep the charge groups and the Q vertex search explicitly separate.
    For Q-based vertex decisions use only result['geometry_q'] and its own columns.
    """
    v, trial = search(
        pmt_ids,
        charges_pe,
        times_ns,
        incoming_particle=incoming_particle,
        pmt_id_space=pmt_id_space,
        event_id=event_id,
        prompt_window_ns=prompt_window_ns,
    )
    return finalize(from_search(v, trial, times_ns, incoming_particle), incoming_particle, rule)


def finalize(v, incoming_particle, rule="deepW"):
    from ..beam.hadron_projection import readout

    w = revise(v, incoming_particle, rule)
    return dict(w, hadron_readout=readout(w))
