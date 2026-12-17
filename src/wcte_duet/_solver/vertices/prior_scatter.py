"""Can light consistent with a decay still require an earlier pion scatter?

Compare a pion followed by a muon with a three-section trajectory. In the
latter, the pion first changes direction and loses kinetic energy. Both
hypotheses obey the same two-body constraint at decay. The candidate range
and the position of the delayed flash come from detector measurements.

The two scores are diagnostics for rejecting a redundant break. They use a
finite search and a local Gaussian approximation, not calibrated odds.
"""

import numpy as np
from scipy.special import logsumexp

from ..decay.decay_chain import (
    GAIN,
    PION,
    Path,
    Trajectory,
    basis,
    linearize,
    material,
    optimize,
    rank,
)

# Same per-axis scatter width and kinetic-energy transfer nodes as the
# one-scatter alternative in decay_chain. Include negligible heavy recoil.
KICK_WIDTH = 0.12
LOSS_MEV = (0.0, 7.5, 15.0, 30.0, 60.0, 120.0)


def shares_muon(q, fractions, beam, muon):
    """Require reciprocal coverage, including every non-incident component."""
    if not beam or fractions.shape[1] < 3 or muon is None:
        return False
    weights = np.minimum(q, 2.0)
    others = np.delete(fractions[:, 1:], beam - 1, axis=1)
    covered = weights @ np.minimum(others, muon[:, None])
    if np.any(2.0 * covered <= weights @ others):
        return False
    # A single PMT can share a muon between several apparent rings.
    # Count its muon contribution only once in the combined comparison.
    total = others.sum(axis=1)
    shared = weights @ np.minimum(total, muon)
    return bool(2.0 * shared > max(weights @ total, weights @ muon))


def upstream_path(path, decay, site, loss):
    """Propagate from the decay back to an earlier energy transfer.

    The material lookup tabulates energy, opening angle and accumulated
    angular variance versus remaining pion range. A change before the
    impulse must leave everything downstream unchanged. A scatter can
    occur inside a diffusion interval, so correct only its upstream part.
    """
    ranges, kinetic, angles, variance = material(PION)
    depth = path.knots[site]
    remaining = np.interp(decay["ki"], kinetic, ranges) + decay["depth"] - depth
    raised = np.interp(remaining, ranges, kinetic) + loss
    if raised > kinetic[-1]:
        return None
    before = np.interp(raised, kinetic, ranges)
    centers = path.ds * (0.5 + np.arange(path.k))
    opening = np.where(
        centers < depth,
        np.interp(before + depth - centers, ranges, angles),
        decay["opening"],
    )
    edges = path.R / path.d * np.arange(path.d + 1)
    ahead = np.maximum(depth - edges, 0.0)
    difference = np.interp(ahead + before, ranges, variance) - np.interp(
        ahead + remaining, ranges, variance
    )
    power = np.maximum(1.0e-10, decay["power"] - np.diff(difference))
    return dict(decay, power=power, opening=opening)


def proposals(path, y, solution):
    """Approximate the likelihood ratio at each earlier site and energy.

    The covariance profiles out the vertex, path, timing-independent light
    scales and angular calibration. For a Gaussian impulse with variance
    added on two axes, integration leaves a 2 by 2 matrix. Its determinant
    accounts for the extra directional freedom.
    """
    info, fit, decay = solution
    path.setup(decay, info["phi"])
    cov, response, curvature, gradient = linearize(path, fit, y)
    size = len(path.sig)
    for site in range(decay["j"]):
        start = 4 + 2 * site
        axes = slice(start, start + 2)
        relative = KICK_WIDTH / path.sig[axes]
        matrix = np.eye(2) + (np.eye(2) - cov[axes, axes]) * np.outer(relative, relative)
        for loss in LOSS_MEV:
            candidate = upstream_path(path, decay, site, loss)
            if candidate is None:
                continue
            change = candidate["opening"] - decay["opening"]
            updated = fit["w"] - response @ change
            shift = relative * updated[axes]
            step = np.linalg.solve(matrix, shift)
            score = (gradient - 0.5 * curvature @ change) @ change
            score += 0.5 * (shift @ step - np.linalg.slogdet(matrix)[1])
            seed = updated + cov[:, axes] @ (relative * step)
            seed[:size] *= path.sig
            # Use the original point when linearization exits the local
            # domain used in the decay search. Refit with the full optics.
            if (
                abs(seed[size - 1]) > 0.035
                or np.linalg.norm(seed[2:4]) > 0.14
                or abs(seed[4 : size - 1]).max() > 0.48
            ):
                seed = fit["point"].copy()
            seed[-3:] = np.clip(seed[-3:], [0.8, 0.008, 0.0], [1.2, 1.0, 1.5])
            yield score, site, loss, seed, candidate


def compare_at_decay(path, y, background, solution):
    """Refit three distinct upstream sites and one energy alternative."""
    info = solution[0]
    grid = sorted(proposals(path, y, solution), key=lambda item: -item[0])
    if not grid:
        return None
    selected = []
    for point in grid:
        if all(other[1] != point[1] for other in selected):
            selected.append(point)
        if len(selected) == 3:
            break
    for point in grid:
        if all(other[1] != point[1] or abs(other[2] - point[2]) >= 15.0 for other in selected):
            selected.append(point)
            break

    def refit(proposal, azimuth, seed):
        _, site, _, _, candidate = proposal
        path.setup(candidate, azimuth)
        start = 4 + 2 * site
        angles = slice(start, start + 2)
        path.sig[angles] = np.hypot(path.sig[angles], KICK_WIDTH)
        fit = path.optimize(y, background, path.sig, seed, steps=8)
        return fit["score"], fit["point"], proposal

    phi = info["phi"]
    peak, seed, best = max((refit(p, phi, p[3]) for p in selected), key=lambda result: result[0])
    # Integrate the unknown decay azimuth as in the original two-body fit.
    step = np.pi / 16.0
    around = [refit(best, phi + dx, seed)[0] for dx in (-step, step)]
    width = max(0.0, 2.0 * peak - sum(around)) / step**2
    phase_cost = 0.5 * np.log1p(2.0 * np.pi * width)
    normalized = max(peak, *around) - phase_cost - np.log(len(grid))
    local = logsumexp([proposal[0] for proposal in grid]) - np.log(len(grid))
    return normalized, local


def compare(length, ids, q):
    """Score a prior scatter against a lone decay at a measured path length."""
    model = Trajectory("pion", length)
    y = np.bincount(model.rev[ids], weights=q / GAIN, minlength=len(model.p))
    background = basis("pion", y)
    smooth = model.optimize(y, background, model.sig)
    choices = list(rank(model, smooth, y))
    path = Path("pion", length)
    single = optimize(path, smooth, y, background, choices, "decay", 3)
    if not single:
        return None
    info = single[0]
    reference = info["score"] - info["phase_cost"]
    solutions = [single]
    seen = {info["j"]}
    # A forced single decay may hide a second change in direction. Allow
    # the decay to move to two other sites with space for the earlier step.
    for _, point, _, _ in sorted(choices, key=lambda item: -item[0]):
        if point["mode"] != "decay" or point["j"] < 1 or point["j"] in seen:
            continue
        same_site = [
            item for item in choices if item[1]["mode"] == "decay" and item[1]["j"] == point["j"]
        ]
        solutions.append(optimize(path, smooth, y, background, same_site, "decay", 1))
        seen.add(point["j"])
        if len(solutions) == 3:
            break
    valid = []
    for solution in solutions:
        if solution:
            trial = compare_at_decay(path, y, background, solution)
            if trial is not None:
                valid.append(trial)
    if not valid:
        return None
    best, local = max(valid, key=lambda result: result[0])
    return float(best - reference), float(local)


def redundant(scores):
    """Keep a scatter unless both comparisons disfavor the extra break."""
    if scores is None or not np.isfinite(scores).all():
        return False
    fitted, local = scores
    return bool(fitted < -np.log(19.0) and local < 0.0)
