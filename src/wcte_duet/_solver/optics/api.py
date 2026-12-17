"""Run the analytic track search for one calibrated WCTE event."""

from contextlib import nullcontext

import numpy as np

from .counting import TrackCounting, use_track_counting
from .fast_track_search import reconstruct_tracks


def fit_hits(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    event_id,
    pmt_id_space,
    prompt_window_ns,
    clock_decimals,
    min_track_pmts,
    track_merge_angle_deg,
):
    """Fit tracks and return the measured charge assigned to each source."""
    counting = TrackCounting(min_track_pmts, track_merge_angle_deg)
    raw = dict(
        raw_pmt_ids=pmt_ids,
        charges=charges_pe,
        times=times_ns,
        pmt_id_space=pmt_id_space,
        prompt_window_ns=prompt_window_ns,
        clock_decimals=clock_decimals,
        incoming_particle=incoming_particle,
    )
    optics = nullcontext()
    if incoming_particle in ("pion", "proton"):
        from .reviews.native_optics import enabled

        optics = enabled()
    with optics as acceleration, use_track_counting(counting):
        prediction, detail, comparison = reconstruct_tracks(raw, event_id, incoming_particle)
    if acceleration is not None:
        comparison["native_optics"] = acceleration

    # Column zero is background, and each pulse's measured charge is conserved.
    fractions = prediction["fractions"]
    if not np.isfinite(fractions).all() or np.min(fractions, initial=0.0) < -1e-12:
        raise ArithmeticError("Invalid fitted charge shares")
    np.testing.assert_allclose(fractions.sum(1), 1.0, atol=1e-10, rtol=0.0)
    return (
        dict(
            prediction,
            hard_labels=fractions.argmax(1),
            shared_charge_pe=prediction["charges"][:, None] * fractions,
        ),
        detail,
        comparison,
    )
