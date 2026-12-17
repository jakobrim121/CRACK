"""Re-evaluate charge sharing and the support test on the nominal digits after the expanded search."""

import numpy as np


def fixed(
    scene, records, selection, event, original, early, log, integrate_pe=True, *, source_times_ns
):
    from ..optics.reviews.expected_dice import partition
    from ..optics.reviews.photon_partition import photon_numbers
    from wcte_duet.support import apply
    from .contiguous_moments import solve

    f, w, rep = selection
    ids = original["pmt_ids"]
    charge = original["charges"]
    allids = event.pmt_ids
    if not len(allids) or len(np.unique(allids)) != len(allids) or f.shape[1] < 2:
        return
    order = np.argsort(allids)
    loc = order[np.searchsorted(allids[order], ids)]
    assert len(np.unique(loc)) == len(loc)
    np.testing.assert_array_equal(allids[loc], ids)
    np.testing.assert_array_equal(event.charges_pe[loc], charge)
    if len(early["nominal_assigned_tubes"]) != f.shape[1] - 1:
        return
    take = np.array(early["retained"], int)
    raw = partition(f, photon_numbers(event.charges_pe), np.minimum(event.charges_pe, 2.0), allids)[
        loc
    ]
    if list(np.sum(raw[:, 1:] > 1.0e-10, 0)) != early["nominal_assigned_tubes"]:
        return

    def keep(p, index):
        unused = np.setdiff1d(np.arange(p.shape[1] - 1), index) + 1
        return np.column_stack([p[:, 0] + p[:, unused].sum(1), p[:, index + 1]])

    if not np.allclose(keep(raw, take), original["fractions"], rtol=0.0, atol=1.0e-10):
        return
    log["verified_full"] = True
    nums = photon_numbers(charge)
    q = np.minimum(charge, 2.0)
    # Earlier digits locate and illuminate the sources. Only nominal
    # digits participate in the expected-Dice charge allocation.
    result = solve(scene, records, selection)
    if result is None:
        signal = f
        log.update(reason="nominal allocation with direct light")
    else:
        signal, info = result[:2]
        log.update(reason="nominal allocation with timed return", integration=info)
    out = partition(keep(signal[loc], take), nums, q, ids)
    if apply(out, ids)[1]["removed"]:
        log.update(reason="nominal allocation would lose assigned support")
        return original["fractions"], None
    log.update(applied=result is not None, nominal_allocation=True)
    if not integrate_pe or result is None or not len(take):
        return out, None
    # The first pulse of each retained channel already lies inside the
    # original interval. Its right endpoint is shared by both searches.
    # Only retained channels and original ring columns enter the decision.
    from .marginal_charge import histograms, allocate_table
    from ..optics.reviews.receiver_dispersion import (
        GAIN_CONCENTRATION,
        shifted_coefficients,
    )
    from time import process_time

    start = process_time()
    lo, hi = early["nominal_gate"]
    assert hi == early["search_gate"][1]
    np.testing.assert_array_equal(event.input_indices[loc], original["input_indices"])
    stamp = source_times_ns[event.input_indices]
    assert np.all((stamp[loc] >= lo) & (stamp[loc] < hi))
    from .. import detector_profile

    if detector_profile.is_data():
        np.testing.assert_array_equal(event.times_ns, np.round(stamp - np.median(stamp), 3))
    else:
        assert np.all((event.times_ns[loc] >= lo) & (event.times_ns[loc] < hi))
    _, _, mom, head, late, mass = result
    obs = scene.selection.obs
    coef = shifted_coefficients(obs, GAIN_CONCENTRATION)
    hist, mu, error, gap = histograms(
        mom, head, late, mass, obs.offsets, coef, photon_numbers(event.charges_pe), 24, True
    )
    assert max(error, gap) < 1.0e-8
    trial = allocate_table(hist[loc][:, take], mu[loc][:, take], np.full_like(nums, 24), ids, q)
    assert np.isfinite(trial).all() and trial.min() > -1.0e-10
    assert trial.shape == out.shape
    ready, status = apply(trial, ids)
    log["expanded_posterior"] = dict(
        error=float(error),
        gap=float(gap),
        removed=status["removed"],
        cpu=process_time() - start,
        columns=int(len(take)),
        reported=int(len(ids)),
        search=int(len(allids)),
    )
    if status["removed"]:
        return out, None
    log["reason"] = "nominal allocation with timed return and PE marginalization"
    return ready, out
