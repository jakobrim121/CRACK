"""Fit a WCTE event and identify the incoming ring without changing its charge allocation.
One worker process per simultaneous event. The default search uses a 3 degree turn for hadrons.
"""

import numpy as np
from ..normalized import aperture_scores


def fit_hits(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    pmt_id_space="wcte",
    event_id=0,
    prompt_window_ns=None,
):
    from ..sharing.visible_rings import fit_hits as reconstruct

    result, diagnostic, meta = reconstruct(
        pmt_ids,
        charges_pe,
        times_ns,
        incoming_particle=incoming_particle,
        pmt_id_space=pmt_id_space,
        event_id=event_id,
        prompt_window_ns=prompt_window_ns,
    )
    votes = aperture_scores(
        result["pmt_ids"],
        result["charges"],
        np.asarray(times_ns)[result["input_indices"]],
        result["fractions"],
        incoming_particle,
    )
    primary = dict(
        beam_column=votes[5] if votes else None,
        conservative_column=None,
        aperture=votes,
        profile=None,
        visible_extent_cm=None,
    )
    return result, dict(diagnostic, primary=primary), meta
