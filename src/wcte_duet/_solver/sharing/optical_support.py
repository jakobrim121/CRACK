"""Check the mixed partition against the independently fitted hadrons.

Use two different tests. Ask whether every mixed group is covered by
a more detailed set of visible hadrons. Conversely, when there is a lone
unexplained companion, ask whether either a slowing hadron or a bending
electron is expected to clear the visibility requirement. A failed
trajectory fit alone never provides a veto.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from ..beam.beam_kink import water
from .companion import clock_at_entry
from wcte_duet.settings import minimum_pmts
from ..light.cone_light import cut_range, medium, trace
from ..light.diffuse_conversion import fit_charged
from ..light.electron_range import evaluate
from .optical_exchange import candidates
from .secondary_budget import occupancy


def expanded(H, b, M, u, ids, q):
    """Propose subdivision only when every current optical group is covered."""
    if not b or not u or H.shape[1] <= M.shape[1]:
        return None
    # An independent split must be visible even without its busiest module.
    # There is one entry per PMT in this automatic, unshifted prompt gate.
    for beam in H[:, 1:].T:
        modules = ids[beam > 0.5] // 100
        if len(modules) - np.bincount(modules).max(initial=0) < minimum_pmts():
            return None

    w = np.minimum(2.0, q)
    image = M[:, 1:]
    had = H[:, 1:]
    total = w @ image
    covered = w @ np.minimum(image, had.sum(1)[:, None])
    if np.any(covered <= 0.5 * total):
        return None
    # Require independent counterparts for all optical secondaries.
    # The primary can cover two physical parts of a continuous-looking image.
    common = np.einsum("i,ijk->jk", w, np.minimum(image[:, :, None], had[:, None, :]))
    dice = 2.0 * common / np.maximum(1.0e-9, total[:, None] + (w @ had)[None, :])
    merit = dice.copy()
    merit[u - 1, b - 1] += had.shape[1]
    i, j = linear_sum_assignment(-merit)
    if np.any((i != u - 1) & (dice[i, j] <= 0.5)):
        return None

    # Where the mixed fit assigns more light than the hadronic fit, retain
    # it in proportion to the supporting tracks on this PMT. Keep the old
    # optical solution accessible in the result for auditing.
    signal = 1.0 - H[:, 0]
    extra = np.maximum(1.0 - M[:, 0] - signal, 0.0)
    shares = np.divide(had, signal[:, None], out=np.zeros_like(had), where=signal[:, None] > 1.0e-6)
    addition = extra[:, None] * shares
    result = H.copy()
    result[:, 0] -= addition.sum(1)
    result[:, 1:] += addition
    return result, b


def extended_image(ids, fractions):
    """Protect spatially distributed light against an unreliable single-track veto.

    A single illuminated module can dominate a short path near the wall.
    Omit the module contributing the most fractional PMTs. If the rest of
    the optical group still contains two visibility thresholds of support,
    allow for overlapping shower products. Neither single-particle fit
    describes this alternative. The sum of PMT fractions measures spatial
    extent and is only a safeguard. It does not count photons or tracks.
    """
    modules = np.bincount(ids // 100, weights=fractions)
    independent = modules.sum() - modules.max(initial=0.0)
    return independent >= 2 * minimum_pmts()


def too_faint(ids, q, t, sp, H, b, M, u):
    """Return True only if both hypotheses fail both PMT support checks.

    One test predicts the number of illuminated tubes including the quiet
    area. The other integrates the unknown number of photoelectrons given
    each measured charge and our estimate of the direct-light fraction.
    """
    if not b or not u or H.shape[1] != 2 or M.shape[1] != 3:
        return False
    j = 3 - u
    if extended_image(ids, M[:, j]) or j not in candidates(H, M, u, q):
        return False
    f = M[:, j]
    entry = clock_at_entry(sp, ids, q, t, H, b)
    if entry is None:
        return False
    depth, slope, clock = entry
    pos, norm, rev, *_ = water(sp)
    result, mass, ix, *_ = fit_charged(pos, norm, rev, ids, q, t, f, clock, slope, depth)
    _, params, axis, (_, gain, prob, field, *_) = result
    material = medium(mass)
    pre = trace(
        pos,
        norm,
        depth + params[2],
        axis,
        params[3],
        params[4],
        material,
        False,
        cut_range(mass, material),
    )
    expected = -np.expm1(-gain * pre).sum()
    if expected >= minimum_pmts():
        return False
    visible = f * prob[ix] * np.clip(pre / np.maximum(field, 1.0e-10), 0.0, 1.0)[ix]
    if occupancy(ids, q, visible)[2] >= 0.5:
        return False
    observation, light = evaluate(np.c_[pos, norm], rev, ids, q, t, f, clock, slope, depth)
    if observation["expected"] >= minimum_pmts() or occupancy(ids, q, light[:, 0])[2] >= 0.5:
        return False
    # A misplaced incident endpoint can make both single-particle
    # predictions too dim. Test a cone at an independently fitted depth.
    from .secondary_arc import coherent

    return not coherent(pos[rev[ids]], ids, q, t, f, depth, clock)
