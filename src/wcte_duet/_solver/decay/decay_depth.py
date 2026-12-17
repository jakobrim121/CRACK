"""Separate a pion from its daughter when a delayed flash supports decay.

The nominal single-track range is held fixed. At each possible decay depth
we use the two-body mass constraint to construct allowed trajectories and
refit the direction, scattering and brightness. The quadrature is a profile
approximation and its support values are not calibrated probabilities.
Lengths are in cm, kinetic energies in MeV, light in photoelectrons.
"""

from functools import lru_cache
import numpy as np
from scipy.special import logsumexp

from ..beam_material import stopping
from .decay_chain import (
    PION,
    Path,
    Trajectory,
    rank,
    material,
    theta,
    water,
    GAIN,
    basis,
    summarize,
)
from ..sharing.secondary_budget import occupancy

MARGIN_MEV = 30.0
N_RAPIDITIES = 7
SPLIT_SUPPORT = 0.95


@lru_cache(maxsize=1)
def silent_path():
    """Approximate proper path length below the pion light threshold.

    A stopping pion can decay in flight after it has gone dark. Represent
    this alternative by integrating dx/(beta*gamma) down to 0.1 MeV, where
    the stopping-power approximation ceases to be useful. The common factor
    1/(c*tau) cancels against the weights for visible trajectories.
    """
    energy = np.linspace(0.1, material(PION)[1][0], 5000)
    momentum = np.sqrt(energy * (energy + 2.0 * PION))
    integrand = PION / (momentum * 10.0 * stopping(energy, PION))
    return float(np.sum(np.diff(energy) * 0.5 * (integrand[1:] + integrand[:-1])))


def _straight(base, model, receivers):
    """No resolved muon. Keep only incident light above the energy margin."""
    index, pmt, _, rate, *_ = base["data"]
    keep = model.opening[index] >= theta(PION, material(PION)[1][0] + MARGIN_MEV)
    light = np.bincount(pmt[keep], weights=rate[keep], minlength=len(base["v"]))
    direct = base["signal"] / base["v"]
    eligible = base["amp"] * light / base["v"]
    zero = np.zeros_like(direct)
    return np.column_stack([direct, zero, eligible, zero])[receivers]


def _azimuth(path, proposal, phi, start, y, background):
    """Profile three points around the linearized best direction."""

    def fit(angle, point):
        path.setup(proposal, angle)
        return path.optimize(y, background, path.sig, point, steps=8)

    step = np.pi / 16.0
    peak = fit(phi, start)
    sides = [fit(phi + delta, peak["point"]) for delta in (-step, step)]
    curvature = max(0.0, (2.0 * peak["score"] - sum(v["score"] for v in sides)) / step**2)
    # A sharp peak spans less azimuth than a nearly flat optimum.
    penalty = 0.5 * np.log1p(2.0 * np.pi * curvature)
    return max([peak] + sides, key=lambda v: v["score"]), penalty


def scan(ids, q, length):
    """Return the straight fit, log integration weights and trial fractions."""
    pos, _, reverse, *_ = water("pion")
    y = np.bincount(reverse[ids], weights=q / GAIN, minlength=len(pos))
    background = basis("pion", y)
    model = Trajectory("pion", length)
    base = model.optimize(y, background, model.sig)
    step = model.R / model.d
    straight = _straight(base, model, reverse[ids])
    weights, alternatives = [], []
    path = Path("pion", length)
    for _, proposal, phi, start in rank(model, base, y):
        if proposal["mode"] != "decay":
            continue
        fitted, penalty = _azimuth(path, proposal, phi, start, y, background)
        branch = (dict(j=proposal["j"]), fitted, proposal)
        info, light = summarize(model, y, branch, base, ids)
        if info["outside"] >= 0.0:
            continue
        kinetic = proposal["ki"]
        momentum = np.sqrt(kinetic * (kinetic + 2.0 * PION))
        interval = step * PION / momentum / N_RAPIDITIES
        weights.append(fitted["score"] - base["score"] - penalty + np.log(interval))
        alternatives.append(light)
    if not alternatives:
        return None
    return straight, np.asarray(weights), np.asarray(alternatives)


def conditional(fractions, light):
    """Allocate existing signal conditionally and background unconditionally.

    For an already assigned prompt pulse, apportion its light in proportion
    to the model's two direct components. Give background the full predicted
    noise probability. Subthreshold fractions are background in both views.
    """
    parent, child, visible_parent, visible_child = light.T
    scale = fractions[:, 1] / np.maximum(parent + child, 1.0e-10) + fractions[:, 0]
    return scale * visible_parent, scale * visible_child


def allocate(ids, q, hadronic, mixed, grid):
    """Apply only to originally single, tagged partitions. None skips a view.

    In the hadronic view integrate the pion over every allowed depth. For a
    mixed split, require joint support at the same depth. Pooling all depths
    before checking visibility can invent a daughter from mutually exclusive
    trajectories. The smaller of the two marginal occupancy probabilities is
    an upper bound on their intersection, not a joint probability.
    """
    straight, log_weights, trials = grid
    probs = np.exp(log_weights - logsumexp(np.r_[log_weights, np.log(silent_path())]))
    pion = pair = support = None
    if hadronic is not None:
        mean = (1.0 - probs.sum()) * straight + np.einsum("i,ijk->jk", probs, trials)
        h, _ = conditional(hadronic, mean)
        if occupancy(ids, q, h)[2] > 0.5:
            pion = np.column_stack([1.0 - h, h])
    if mixed is not None:
        weight = np.zeros_like(probs)
        for i in np.flatnonzero(probs > 1.0e-7):
            h, u = conditional(mixed, trials[i])
            weight[i] = probs[i] * min(occupancy(ids, q, h)[2], occupancy(ids, q, u)[2])
        support = float(weight.sum())
        if support > SPLIT_SUPPORT:
            mean = np.einsum("i,ijk->jk", weight / support, trials)
            h, u = conditional(mixed, mean)
            if min(occupancy(ids, q, h)[2], occupancy(ids, q, u)[2]) > 0.5:
                pair = np.column_stack([1.0 - h - u, h, u])
    return pion, pair, support
