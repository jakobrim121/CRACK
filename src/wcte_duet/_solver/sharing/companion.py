"""Review charged tracks near the first interaction using measured light alone.

An observed second image need not be hadronic. Keep the optical and
hadronic interpretations separate. In particular, the beam column never
gives up any charge during this review.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..beam.beam_kink import water
from ..beam.beam_profile import response
from ..light.cone_light import check
from .secondary_budget import occupancy
from ..light.sky import search

LOG_ODDS = np.log(19.0)
MAX_CONE_DEG = np.degrees(np.arccos(1.0 / 1.344))
PE_CAP = 2.0


def remove_muon(F, beam, q, muon):
    """Identify a single secondary supported by the independent decay fit.

    Both assignments must place a majority of their capped charge in their
    shared portion. This prevents a small recoil overlapping a large muon
    from being removed. The muon stays present in the optical readout.
    """
    if muon is None or not beam or F.shape[1] < 3:
        return None
    w = np.minimum(q, PE_CAP)
    others = [j for j in range(1, F.shape[1]) if j != beam]
    col = max(others, key=lambda j: w @ np.minimum(muon, F[:, j]))
    common = w @ np.minimum(muon, F[:, col])
    if 2.0 * common <= max(w @ muon, w @ F[:, col]):
        return None
    # Background in the hadronic view includes all non-hadronic charge.
    result, tag = exclude_secondary(F, beam, col)
    return result, tag, col


def origin(beam, ids, q, weights):
    """Estimate depth and clock with the entry-axis response library.

    The three weights use raw charge, capped charge and occupancy. Their
    median limits the influence of a few saturated receivers.
    """
    templates, lengths, ranges, lookup = response(beam)
    pos, _, _, distance, _, angle = water(beam)
    index = lookup[ids]
    if np.any(index < 0):
        raise ValueError("Unknown receiver")
    field = np.zeros((len(templates), 3))
    np.add.at(field, index, np.stack((weights * q, weights * np.minimum(q, 2.0), weights), axis=1))
    if np.any(field.sum(0) <= 0):
        return None
    score = np.sqrt(field.T / field.sum(0)[:, None]).astype(np.float32) @ templates
    best = score.argmax(1)
    depth = float(np.median(lengths[best]))
    residual = float(np.median(ranges[best]))
    # The average opening angle sets the incident particle speed.
    start = np.interp(residual, distance, angle)
    end = np.interp(residual - depth, distance, angle)
    theta = 0.5 * (start + end)
    slope = 1.344 * np.cos(theta) / 29.9792458
    xyz = pos[index]
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    emission = np.clip(xyz[:, 2] - radius / np.tan(theta), 0.0, depth)
    delay = emission * slope + np.hypot(xyz[:, 2] - emission, radius) * (1.388 / 29.9792458)
    return depth, slope, delay, residual


def clock_at_entry(sp, ids, q, t, F, b, *, include_range=False):
    """Estimate a common time origin by a robust charge-weighted median."""
    axis = origin(sp, ids, q, F[:, b])
    if axis is None:
        return None
    depth, slope, delay, residual = axis
    weights = np.minimum(q, PE_CAP) * F[:, b]
    order = np.argsort(t - delay)
    median = np.searchsorted(np.cumsum(weights[order]), 0.5 * weights.sum())
    clock = (t - delay)[order[median]]
    if include_range:
        return depth, slope, clock, residual
    return depth, slope, clock


def confirmed(fit, ids, M, tag, q, y):
    """Require both an annular image and a viable charged trajectory.

    These are development criteria for comparing two approximate optical
    models. The contrast is not a calibrated probability of an interaction.
    """
    if fit["turn"] < MAX_CONE_DEG or fit["model_occ"] < minimum_pmts():
        return False
    if fit["ch"] <= 6 * LOG_ODDS or fit["diff"] <= LOG_ODDS:
        return False
    if fit["root"] >= 0.5 or not 0.2 < fit["scale"] < 2.0 or fit["tail"] <= 5.0:
        return False
    if abs(fit["dt"]) > 0.85 or fit["jitter"] > 1.7:
        return False
    # A crowded shower can have a bright arc but still leave a second
    # unmodelled concentration of light. Count PE above the diffuse cap.
    if fit["left"] > minimum_pmts() * PE_CAP:
        return False
    # A threshold-crossing source must light the required number of distinct PMTs
    # before falling through the eligibility margin. Account for the
    # calibrated PE distribution on a shared or low-charge receiver.
    if occupancy(ids, q, y)[2] < 0.5:
        return False
    # A matching component must already exist in the mixed fit. Never
    # count the mixed beam column as confirmation of its own daughter.
    cols = [i for i in range(1, M.shape[1]) if i != tag]
    if not cols:
        return False
    w = np.minimum(q, PE_CAP)
    overlap = w @ np.minimum(M[:, cols], y[:, None])
    dice = 2 * overlap / np.maximum(w @ M[:, cols] + w @ y, 1.0e-9)
    return np.max(dice) >= 0.5


def review(ids, q, t, sp, F, b, M, u, flight, muon):
    """Return hadronic fractions, beam index, action and associated column."""
    original = (F, b, "unchanged", 0)
    if not b or sp == "muon" or flight is None:
        return original
    if not flight:
        update = remove_muon(F, b, q, muon)
        if update:
            fractions, tag, index = update
            return fractions, tag, "muon", index
        return original
    look_for_track = M.shape[1] > F.shape[1] and np.count_nonzero(F[:, 0] >= 0.5) >= minimum_pmts()
    check_conversion = F.shape[1] > 2 and np.any(q * M[:, 0] > PE_CAP)
    if not look_for_track and not check_conversion:
        return original
    entry = clock_at_entry(sp, ids, q, t, F, b)
    if entry is None:
        return original
    depth, slope, clock = entry
    pos, norm, rev, *_ = water(sp)
    if look_for_track:
        trial = search(pos, norm, rev, ids, q, t, F, b, depth, slope, clock)
        if trial and trial[0]["tubes"] >= 10:
            fit, y = check(pos, norm, rev, ids, q, t, F[:, 0], clock, slope, trial[0])
            if confirmed(fit, ids, M, u, q, y):
                corrected = np.column_stack([F, y])
                corrected[:, 0] -= y
                return corrected, b, "secondary", F.shape[1]
    if check_conversion:
        from ..light.diffuse_conversion import candidate

        index = candidate(pos, norm, rev, ids, q, t, F, b, M, clock, slope, depth)
        if index is not None:
            # Defer removal until after reciprocal charge balancing so
            # that the incoming assignment stays exactly as it was.
            return F, b, "conversion", index
    return original


def exclude_secondary(fractions, beam, index):
    """Move a non-hadronic group to background and preserve the beam."""
    if not 0 < index < fractions.shape[1] or index == beam:
        raise ValueError("Expected a non-beam secondary")
    result = np.delete(fractions, index, axis=1)
    result[:, 0] += fractions[:, index]
    return result, beam - int(index < beam)
