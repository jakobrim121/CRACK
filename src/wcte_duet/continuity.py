"""Recover a coherent optical arc without changing the incident track estimate.

A direction from a point emitter to a PMT lies on the unit sphere. A cone
cuts that sphere in a plane. Its normal is the track axis and its offset
determines the opening angle. Fitting that plane frees the axis from the
nominal beam direction. The first fit never sees the disputed light.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from wcte_duet.settings import minimum_pmts

FloatArray = NDArray[np.float64]
GROUP_INDEX = 1.388
LIGHT_SPEED_CM_NS = 29.9792458
TIME_SCALE_NS = 1.7
PORT_RADIUS_CM = 4.0
ANGULAR_FLOOR_DEG = 2.0
MIN_ARC_PMTS = 8


@dataclass(frozen=True)
class ArcReview:
    """Report the test outcome and restored fraction of each measured pulse."""

    reason: str
    restored: FloatArray
    core_opening_deg: float | None = None
    combined_opening_deg: float | None = None
    axis_change_deg: float | None = None
    time_offset_ns: float | None = None
    compatible_share: float | None = None

    @property
    def applied(self) -> bool:
        return self.reason == "accepted"


@dataclass(frozen=True)
class _Cone:
    axis: FloatArray
    opening_deg: float
    width_deg: float
    thickness_ratio: float
    residual_deg: FloatArray

    def standardized(self, distance_cm: FloatArray) -> FloatArray:
        port_blur = np.degrees(np.arctan(PORT_RADIUS_CM / distance_cm))
        return self.residual_deg / np.sqrt(self.width_deg**2 + port_blur**2 + ANGULAR_FLOOR_DEG**2)


def _median(values: FloatArray, weights: FloatArray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])


def _angle_deg(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _fit_cone(rays: FloatArray, weights: FloatArray) -> _Cone:
    centroid = weights @ rays / weights.sum()
    centered = rays - centroid
    covariance = (centered.T * weights) @ centered / weights.sum()
    variance, basis = np.linalg.eigh(covariance)
    axis = basis[:, 0]
    if axis @ centroid < 0:
        axis = -axis
    theta = _angle_deg(rays @ axis)
    opening = _median(theta, weights)
    residual = theta - opening
    # 1.4826 makes the median absolute deviation a Gaussian sigma estimate.
    width = 1.4826 * _median(np.abs(residual), weights)
    # A line or a patch of coincident rays has no identifiable plane.
    ratio = np.inf if variance[1] <= 1e-9 else np.sqrt(max(variance[0], 0) / variance[1])
    return _Cone(axis, opening, width, float(ratio), residual)


def recover_arc(
    ids: NDArray,
    charges_pe: FloatArray,
    times_ns: FloatArray,
    positions_cm: FloatArray,
    prior: FloatArray,
    prior_tag: int,
    mixed: FloatArray,
    tag: int,
) -> ArcReview:
    """Test an incident-shaped optical continuation in prompt-row order.

    Positions are vectors from the entrance window. Both fraction tables
    must refer to the same prompt PMTs. Column zero is unassigned. The tag
    of the earlier optical fit can differ from the final mixed column.
    """
    zero = np.zeros(len(ids))
    if not prior_tag or not tag:
        return ArcReview("no incident candidate", zero)
    earlier = prior[:, prior_tag]
    current = mixed[:, tag]
    kept = np.minimum(earlier, current).clip(min=0)
    # The two budgets are local to each PMT. No other component can pay
    # for a repair. Even on acceptance, a PMT can recover at most its loss.
    lost = np.minimum(earlier - current, mixed[:, 0] - prior[:, 0]).clip(min=0)
    if np.unique(ids[kept > 0.5]).size < minimum_pmts():
        return ArcReview("insufficient retained support", zero)

    def enough(mask):
        channels = np.unique(ids[mask])
        return channels.size >= MIN_ARC_PMTS and np.unique(channels // 100).size >= 2

    if not enough(lost > 0.5):
        return ArcReview("insufficient missing sector", zero)
    weights = np.minimum(charges_pe, 2.0)
    retained, missing = weights * kept, weights * lost
    radius = np.linalg.norm(positions_cm, axis=1)
    if (
        not np.isfinite(radius).all()
        or np.any(radius <= 0)
        or min(retained.sum(), missing.sum()) <= 0
    ):
        return ArcReview("invalid geometry or zero signal", zero)

    rays = positions_cm / radius[:, None]
    core = _fit_cone(rays, retained)
    combined = _fit_cone(rays, retained + missing)
    tilt = float(_angle_deg(core.axis @ combined.axis))
    corrected = times_ns - radius * (GROUP_INDEX / LIGHT_SPEED_CM_NS)
    delay = corrected - _median(corrected, retained)
    phase = _median(delay, missing)
    jitter = 1.4826 * _median(np.abs(delay - phase), missing)

    # Check that the original fit predicts the arc BEFORE allowing the
    # combined fit to tighten its boundary. This rejects self-seeded arcs.
    core_distance = np.abs(core.standardized(radius))
    joint_distance = np.abs(combined.standardized(radius))
    prompt = np.abs(delay) <= TIME_SCALE_NS
    strict = (core_distance <= 2) & (joint_distance <= 2) & prompt
    agreement = float(missing @ strict / missing.sum())
    details = (core.opening_deg, combined.opening_deg, tilt, phase, agreement)
    if (
        core.thickness_ratio > 0.25
        or tilt > 5
        or max(core.width_deg, combined.width_deg) > 6
        or max(core.opening_deg, combined.opening_deg) > 45
    ):
        return ArcReview("unstable cone", zero, *details)
    if abs(phase) > TIME_SCALE_NS / 2 or jitter > TIME_SCALE_NS:
        return ArcReview("incompatible clock", zero, *details)
    if agreement < 0.75:
        return ArcReview("weak independent prediction", zero, *details)

    accepted = (core_distance <= 3) & (joint_distance <= 2) & (np.abs(delay) <= 2 * TIME_SCALE_NS)
    restored = np.where(accepted, lost, 0.0)
    if not enough(restored > 0.5):
        return ArcReview("insufficient coherent sector", zero, *details)
    return ArcReview("accepted", restored, *details)


def recover_module(ids, charges_pe, times_ns, positions_cm, prior, prior_tag, mixed, tag):
    """Predict a missing section on one multi-PMT module from all the others.

    Only try a single optical group. Require an earlier assignment to that
    same group and use every PMT's lost fraction as a hard upper bound.
    Exclude the entire module when estimating the cone and event clock.
    The unobserved interval must be bracketed by well-timed light on both
    sides of the cone. Never chain a recovery into another extrapolation.
    """
    if not prior_tag or tag != 1 or mixed.shape[1] != 2:
        return None
    beam, background = mixed[:, tag], mixed[:, 0]
    budget = np.maximum(0.0, np.minimum(prior[:, prior_tag] - beam, background - prior[:, 0]))
    active = (background > 0.5) & (budget > 0.5)
    if np.count_nonzero(active) < 5:
        return None
    modules = ids // 100
    candidates = np.flatnonzero(np.bincount(modules[active]) >= 5)
    if len(candidates) != 1:
        return None
    held = modules == candidates[0]
    retained = (beam > 0.5) & ~held
    if retained.sum() < 25 or len(np.unique(modules[retained])) < 5:
        return None
    r = np.linalg.norm(positions_cm, axis=1)
    if np.any(r <= 0.0) or not np.all(np.isfinite(r)):
        return None
    rays = positions_cm / r[:, None]
    w = np.minimum(charges_pe, 2.0)
    initial = _fit_cone(rays, w * beam * retained)
    strong = retained & (np.abs(initial.standardized(r)) < 2.5)
    if strong.sum() < max(25, 0.8 * retained.sum()):
        return None
    cone = _fit_cone(rays, w * beam * strong)
    if not 12.0 <= cone.opening_deg <= 45.0 or cone.thickness_ratio > 0.22 or cone.width_deg > 4.0:
        return None
    residual = cone.standardized(r)
    time = times_ns - r * (GROUP_INDEX / LIGHT_SPEED_CM_NS)
    dt = time - _median(time, w * beam * strong)
    good = strong & (np.abs(residual) < 2.0) & (np.abs(dt) < 1.5 * TIME_SCALE_NS)
    if good.sum() < 20:
        return None

    axis = cone.axis
    x = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    x /= np.linalg.norm(x)
    azimuth = np.arctan2(rays @ np.cross(axis, x), rays @ x)
    missing = held & (background > 0.5)
    center = np.arctan2(np.sin(azimuth[missing]).sum(), np.cos(azimuth[missing]).sum())
    relative = np.degrees((azimuth[good] - center + np.pi) % (2 * np.pi) - np.pi)
    if relative.min() >= 0.0 or relative.max() <= 0.0:
        return None
    low, high = -relative[relative < 0].max(), relative[relative > 0].min()
    if max(low, high) > 45.0 or low + high > 65.0:
        return None
    ok = held & active & (np.abs(residual) < 2.0) & (np.abs(dt) < TIME_SCALE_NS)
    if ok.sum() < 5:
        return None
    share = (w[ok] @ budget[ok]) / (w[missing] @ background[missing])
    similarity = np.exp(-0.5 * (residual**2 + (dt / TIME_SCALE_NS) ** 2))
    clock = dt[ok].mean()
    if share < 0.75 or similarity[ok].mean() <= np.exp(-0.5) or abs(clock) >= TIME_SCALE_NS / 2.0:
        return None
    restored = ok * budget * similarity
    combined = _fit_cone(rays, w * (beam + restored))
    return ArcReview(
        "accepted",
        restored,
        cone.opening_deg,
        combined.opening_deg,
        float(_angle_deg(cone.axis @ combined.axis)),
        float(clock),
        float(share),
    )
