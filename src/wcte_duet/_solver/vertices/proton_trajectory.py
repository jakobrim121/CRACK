"""Independent proton entrance light and a two-segment track within one event.

The flash test uses all prompt channels. The trajectory test asks if one
discrete turn describes the light assigned to the beam better than ordinary
angular diffusion. Neither test uses a simulated energy, angle or vertex.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...vertex import ProtonReview, _position_cm
from ..views.cessation_view import examine, library
from .entrance_light import other_modules, substep_templates
from ..views.radiance_view import GAIN, PORT
from .scatter_endpoint import SectionPath, _score
from .timed_endpoint import INDEX_WIDTH, PHASE_INDEX, OpticalPath, medium


@lru_cache(maxsize=1)
def _templates():
    """Cache the detector response only. There is no event state in this cache."""
    positions, _, index, *_ = medium("proton")
    average, modules = other_modules(positions, index)
    light, _, extent, length, *_ = library("proton")
    # Require a visible residual range and keep the full set of proton
    # speeds. Near threshold, nearby energies give different cone angles.
    use = (length <= 60.0) & (extent >= length + 10.0) & (length % 3.0 == 0.0)
    direct, depth = substep_templates(light[use].astype(float), length[use])
    signal = 0.9 * direct
    return index, average, depth, signal, average.dot(signal.T).T, modules


@dataclass
class Flash:
    depth: float
    gain: float
    contrast: float
    uncapped: float
    preferred: bool


def flash(ids, charges):
    """Compare a short incident segment with a longer track and diffuse light.

    Each template predicts charge at *every* tube. A bright tube is capped
    at three photoelectrons for selection. Full charge independently checks
    whether the same early solution beats tracks of 21 cm or more.
    """
    index, average, depth, direct, nearby, _ = _templates()
    rows = index[ids]
    y = np.bincount(rows, weights=charges / GAIN, minlength=direct.shape[1])
    floor = max(0.002, 0.02 * y.mean())
    # The tested path already contributes to the local average. Subtract
    # that part before using the average as the diffuse component.
    mu = direct + np.maximum(floor, (average @ y)[None, :] - nearby)
    hit = np.flatnonzero(y > 0.0)
    log_ratio = np.log(mu[:, hit] / mu[-1, hit])
    cost = mu.sum(axis=1) - mu[-1].sum()
    full = log_ratio @ y[hit] - cost
    capped = log_ratio @ np.minimum(y[hit], 3.0) - cost
    near = (depth > 0) & (depth <= 12.0)
    far = depth >= 21.0
    best = int(np.argmax(np.where(near, capped, -np.inf)))
    return Flash(
        depth=float(depth[best]),
        gain=float(capped[best]),
        contrast=float(capped[best] - capped[far].max()),
        uncapped=float(full[best] - full[far].max()),
        preferred=bool(near[capped.argmax()]),
    )


class ProtonPath(SectionPath):
    """Slowing proton with fine angle sampling at the entrance.

    Use the same differentiable charge and timing response as the pion fit.
    Sections are integration intervals. Only one boundary may have a sudden
    direction change. Other direction changes follow scattering in water.
    """

    iterations = 45

    def __init__(self, ids, q, t, share, length, extent, sigma):
        OpticalPath.__init__(self, "proton", ids, q, t, share, True)
        self.n = max(12, int(np.ceil(length / 2.0)))
        self.u = (np.arange(self.n) + 0.5) / self.n
        # Keep boundaries near the entrance even on very long paths. Snap
        # them to integration cells so neither segment gets fractional rays.
        grid = np.r_[0, 2, 5, 9, 14, 22, np.arange(36, length - 6, 17), length]
        edges = np.unique(np.rint(np.minimum(grid, length) * self.n / length).astype(int))
        self.edge = edges
        self.sections = n = len(edges) - 1
        self.section = np.searchsorted(edges[1:], np.arange(self.n), side="right")
        self.lever = np.clip(
            self.u[:, None] - edges[None, :-1] / self.n, 0.0, np.diff(edges)[None, :] / self.n
        )
        # Angular diffusion integrated over each section. The covariance
        # of the average tangent with a later tangent is half its increment.
        knots = np.maximum(0.5, extent - length * edges / self.n)
        dv = np.maximum(1.0e-7, -np.diff(np.interp(knots, self.range, self.scattering)))
        prior = np.r_[0.0, np.cumsum(dv)[:-1]]
        cov = (prior + 0.5 * dv)[np.minimum.outer(np.arange(n), np.arange(n))]
        cov[np.diag_indices(n)] -= dv / 6.0
        self.cov = cov + sigma**2
        self.root = np.linalg.cholesky(self.cov)
        theta = np.interp(extent - 0.5 * length, self.range, self.angle)
        self.width = (INDEX_WIDTH / (PHASE_INDEX * max(0.3, np.tan(theta)))) ** 2 + np.mean(
            np.minimum(dv, 0.01)
        ) / 6.0
        # Transverse entry offsets (cm), total length (cm), log residual
        # range, spectral offset, log yield, log background, clock (ns)
        # and independent normalized tangent increments in two projections.
        step = max(4.0, 0.12 * length)
        self.scale = np.r_[2.3, 2.7, step, 0.6, 0.008, 0.12, 1.0, 1.0, np.ones(2 * n)]
        self.prior = np.r_[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, np.ones(2 * n)]
        residual = np.log(max(0.5, extent - length))
        sky = np.log(0.1 * self.light.sum() / len(self.light))
        self.initial = np.r_[0.0, 0.0, length, residual, 0.0, 0.0, sky, self.clock, np.zeros(2 * n)]
        self.bounds = (
            [(-3.0, 3.0)] * 2
            + [
                (
                    (max(0.75, length * 0.4) - length) / step,
                    (min(285.0, 1.6 * length + 8.0) - length) / step,
                ),
                (
                    max(-6.0, (np.log(0.3) - residual) / 0.6),
                    min(6.0, (np.log(1500.0) - residual) / 0.6),
                ),
                (-3.0, 3.0),
                (-2.5, 2.5),
                (-5.0, 2.6),
                (-5.0, 5.0),
            ]
            + [(-5.0, 5.0)] * (2 * n)
        )
        self.jac = np.zeros((self.n, 9, len(self.scale)))

    def release(self, boundary):
        """A 0.10 rad direction change is common to all downstream tangents."""
        shift = (np.arange(self.sections) >= boundary) * 0.10
        self.root = np.linalg.cholesky(self.cov + np.outer(shift, shift))


@dataclass
class Trajectory:
    end: np.ndarray
    point: np.ndarray
    depth: float
    angle: float
    gain: float
    robust_gain: float
    free_gain: float
    boundaries: int
    smooth_converged: bool
    bend_converged: bool
    length_span: float


def compare(ids, q, t, share, sigma, distance):
    """Compare smooth and broken paths on exactly the same prompt pulses."""
    if q @ share <= 20.0:
        return None
    view = dict(
        beam_column=1, groups=dict(charges=q, pmt_ids=ids, fractions=np.c_[1 - share, share])
    )
    start = examine(view, "proton")
    if not start:
        return None
    seed = start["light"]
    if seed["length"] < 10.0 and distance <= 15.0:
        return None
    track = ProtonPath(ids, q, t, share, seed["length"], seed["range"], sigma)
    # The optimizer tests every parameter, including nuisance terms. Track
    # the endpoint length separately to quantify motion in the final steps.
    lengths = []

    def record(x):
        lengths.append(track.initial[2] + x[2] * track.scale[2])

    base, params = track.fit(callback=record)
    if not np.isfinite(base["score"]):
        return None
    slopes = track.root @ params[8:].reshape(-1, 2)
    natural, sky, end = track.rays(params)
    expected, prompt = track.rates(natural)
    reference = _score(track.light, expected + sky, prompt + sky)

    # First let the bright continuation choose its own axis. This also
    # supplies a null model for a track already tilted at the entrance.
    track.release(0)
    init = params.copy()
    init[8:] = np.linalg.solve(track.root, slopes).ravel()
    free, values = track.fit(init)
    if not np.isfinite(free["score"]):
        return None
    tangent = track.root @ values[8:].reshape(-1, 2)
    winner = None
    for j in range(1, track.sections):
        track.release(j)
        init = values.copy()
        seed_axis = tangent.copy()
        seed_axis[:j] = 0.0
        init[8:] = np.linalg.solve(track.root, seed_axis).ravel()
        fit, solution = track.fit(init)
        score = fit["score"]
        if np.isfinite(score) and (winner is None or score > winner[0]):
            winner = score, j, solution, fit
    if winner is None:
        return None
    score, j, solution, fit = winner
    track.release(j)
    rays, sky, _ = track.rays(solution)
    cut = track.edge[j]
    pre, early = track.rates(rays[:cut])
    post, late = track.rates(rays[cut:])
    arrival = early + late + sky
    gain = score - base["score"]
    # A hot tube or a single module must not determine the boundary.
    improvement = _score(track.light, pre + post + sky, arrival) - reference
    by_module = np.bincount(_templates()[-1], weights=improvement)
    if not np.isfinite(by_module).all():
        return None
    ds = fit["length"] / track.n
    spot = np.r_[fit["entry_x"], fit["entry_y"], 0.0]
    point = spot + ds * rays[:cut, 3:6].sum(axis=0)
    angle = np.arccos(np.clip(rays[cut - 1, 3:6] @ rays[cut, 3:6], -1, 1))
    return Trajectory(
        end=end,
        point=point,
        depth=float(ds * cut),
        angle=float(np.degrees(angle)),
        gain=float(gain),
        robust_gain=float(gain - by_module.max()),
        free_gain=float(score - free["score"]),
        boundaries=track.sections - 1,
        smooth_converged=bool(base["converged"]),
        bend_converged=bool(fit["converged"]),
        length_span=float(np.ptp(lengths[-5:])) if lengths else 0.0,
    )


# The shift threshold is approximately one photocathode diameter, a
# stability margin for competing positions, not a ring separation cut.
_MARGIN_CM = 7.7
_SCORE = np.log(19.0)


def _choose(old, source, light, path):
    """Select a displacement from the beam port and grade competing positions."""
    distance = np.linalg.norm(old)
    short = light.preferred and min(light.gain, light.contrast, light.uncapped) > _SCORE
    if short and light.depth + _MARGIN_CM < distance:
        return "entrance", np.array([0.0, 0.0, light.depth]), "ambiguous"
    if path is None:
        return "retained", None, "unassessed"

    # Penalize scanning several possible boundaries. Require a gain even
    # with the best module removed and evidence against a straight beam
    # with arbitrary initial tilt, or evidence that this tilt is unusual.
    backup = source in ("beam", "depth", "all_pmts")
    scan = np.log(path.boundaries)
    significant = (
        path.gain > 2 * _SCORE + scan
        and path.robust_gain > 2 * _SCORE
        and (path.gain - path.free_gain > _SCORE or path.free_gain > 2 * _SCORE)
    )
    # A very early split has to be compatible with the entire prompt field.
    # The two tolerances are empirical safeguards for a bright continuation.
    compatible = path.depth > 12.0 or (
        light.contrast > -2 * path.robust_gain
        and (light.uncapped > -5 * path.robust_gain or light.contrast > 0.0)
    )
    if (
        significant
        and compatible
        and path.depth + _MARGIN_CM < distance
        and (not backup or light.contrast > 0.0)
    ):
        return "bend", path.point, "ambiguous"

    delta = np.linalg.norm(path.end) - distance
    agree = abs(delta) <= _MARGIN_CM
    rival = path.gain > _SCORE + scan or (short and abs(light.depth - distance) > _MARGIN_CM)
    # Agreement is a separate question from formal optimizer convergence.
    # Demand stability to within one cm over the last five accepted steps.
    supported = agree and not (rival or backup) and path.length_span < 1.0
    quality = "supported" if supported else "ambiguous"
    # Refine similar geometric measurements symmetrically. For ordinary
    # endpoints use the smooth trajectory directly. Never push a well
    # separated estimate downstream to chase a bright continuation.
    if distance > 10.0:
        if agree and source == "geometry":
            return "profile", 0.5 * (path.end + old), quality
        if (agree and source in ("endpoint", "secondary")) or (delta < -_MARGIN_CM and not backup):
            return "profile", path.end, quality
    return "retained", None, quality


def review_proton(ids, charges, times, hadronic, previous, source, sigma_mrad):
    """Test a reported vertex after all ring decisions, in the reported frame.

    A missing measurement, an unsupported channel or repeated pulses on the
    same PMT cannot be resolved by this single-pulse model. In these cases
    preserve the previous result and report that it could not be assessed.
    """
    skipped = ProtonReview("retained", "unassessed", beam_sigma_mrad=sigma_mrad)
    if previous is None or not len(ids) or charges.sum() < 1.0 or len(np.unique(ids)) != len(ids):
        return skipped
    index = _templates()[0]
    if ids.min() < 0 or ids.max() >= len(index) or np.any(index[ids] < 0):
        return skipped
    origin = np.asarray(_position_cm(PORT))
    old = np.asarray(previous) - origin
    light = flash(ids, charges)
    path = None
    b = hadronic.beam_column
    if b:
        path = compare(
            ids, charges, times, hadronic.fractions[:, b], sigma_mrad * 0.001, np.linalg.norm(old)
        )
    decision, change, quality = _choose(old, source, light, path)
    return ProtonReview(
        decision=decision,
        reliability=quality,
        position_cm=tuple(map(float, origin + change)) if change is not None else None,
        short_depth_cm=light.depth,
        short_contrast=light.contrast,
        bend_depth_cm=float(path.point[2]) if path else None,
        bend_angle_deg=path.angle if path else None,
        bend_gain=path.robust_gain if path else None,
        profile_depth_cm=float(path.end[2]) if path else None,
        beam_sigma_mrad=sigma_mrad,
        profile_converged=path.smooth_converged if path else None,
        bend_converged=path.bend_converged if path else None,
        profile_span_cm=path.length_span if path else None,
    )
