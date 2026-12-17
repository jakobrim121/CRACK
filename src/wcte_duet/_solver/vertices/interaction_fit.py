"""K with the all-PMT confirmation and optional vertex estimates from missing light.
No operating point depends on labels, beam energy or event identity.
"""

from .range_junction import finalize as range_fit
from ..beam.confirm_first import review
from ..views.ranging_view import compare
from ..optical_endpoint import select


def interpret(W, incoming_particle, times_ns, *, estimate=True, alternatives=False):
    k = range_fit(W, incoming_particle, times_ns)
    out = review(k, incoming_particle)
    need = estimate and not out["first_vertex"]
    tests = compare(W, incoming_particle) if need or alternatives else None
    if estimate:
        for name, mode in [("candidate", "natural"), ("strict_candidate", "full")]:
            out[name] = select(out, incoming_particle, tests, mode)
    if incoming_particle == "proton":
        # Retain the range hypotheses already evaluated for this track.
        out["proton_range"] = tests
    if alternatives:
        from ..sharing.secondary_clock import assemble
        from ..views.wavefront_view import clocks
        import numpy as np

        records = clocks(W, incoming_particle, np.asarray(times_ns), tests)
        out["timed_hadron"] = assemble(out, records)
        out["unconfirmed"] = k
    return out


def fit_hits(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    pmt_id_space="wcte",
    event_id=0,
    prompt_window_ns=None,
    estimate=True,
    alternatives=False,
):
    from ..tracks.width_review import fit_hits as run

    W = run(
        pmt_ids,
        charges_pe,
        times_ns,
        incoming_particle=incoming_particle,
        pmt_id_space=pmt_id_space,
        event_id=event_id,
        prompt_window_ns=prompt_window_ns,
    )
    return interpret(W, incoming_particle, times_ns, estimate=estimate, alternatives=alternatives)
