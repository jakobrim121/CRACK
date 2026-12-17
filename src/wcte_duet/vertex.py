"""Expose the existing position estimate for the first change along the beam."""

from dataclasses import dataclass
from math import isfinite, log
from typing import Literal

from ._solver import detector_profile

# The measured and internal tables describe identical channels. The survey
# origin is lower than the solver origin by this distance, with parallel
# axes. Apply the translation only to absolute positions as they leave
# the solver. Track lengths, directions and times are frame independent.
_WCTE_Y_OFFSET_CM = 42.476249695


def _position_cm(point) -> tuple[float, float, float]:
    x, y, z = map(float, point)
    if detector_profile.is_data():
        y += _WCTE_Y_OFFSET_CM
    return x, y, z


@dataclass(frozen=True)
class VertexEstimate:
    """One position hypothesis in the detector frame given by result.vertex_frame.

    The beam travels approximately along +z. The point may describe an
    optical endpoint even when no outgoing direction was measured. Check
    the in-flight decision separately. Optical groups may have changed
    since the solver made this estimate, so no group indices are attached.
    """

    position_cm: tuple[float, float, float]
    source: Literal["geometry", "transport", "loss", "secondary", "endpoint"]
    angle_deg: float | None = None


def first_position(output: dict, *, elastic_turn: dict | None = None) -> VertexEstimate | None:
    """Read the solver's turn first, then its incoming-light endpoint.

    An outgoing direction measured at a pre-existing endpoint refines its
    interpretation without moving the point. Preserve the solver's choice
    even if the resulting position lies just outside the active volume.
    """
    point = output.get("extended_vertex") or output.get("candidate")
    if not point and elastic_turn is not None:
        point = dict(elastic_turn, source="geometry")
    if not point:
        return None
    x, y, z = _position_cm(point["vertex_cm"])
    if not all(isfinite(v) for v in (x, y, z)):
        return None
    angle = point.get("angle_deg")
    if angle is not None:
        angle = float(angle)
        if not isfinite(angle):
            angle = None
    return VertexEstimate((x, y, z), point["source"], angle)


@dataclass(frozen=True)
class ProtonReview:
    """Evidence for the earliest change in the incoming proton trajectory.

    A replacement is in the event's reported coordinate frame. Otherwise
    the original measurement stays in force. Scores are log likelihood
    contrasts with physical constraints, not calibrated probabilities.
    """

    decision: Literal["retained", "entrance", "bend", "profile"]
    reliability: Literal["supported", "ambiguous", "unassessed"]
    position_cm: tuple[float, float, float] | None = None
    short_depth_cm: float | None = None
    short_contrast: float | None = None
    bend_depth_cm: float | None = None
    bend_angle_deg: float | None = None
    bend_gain: float | None = None
    profile_depth_cm: float | None = None
    beam_sigma_mrad: float | None = None
    profile_converged: bool | None = None
    bend_converged: bool | None = None
    profile_span_cm: float | None = None

    @property
    def angle_deg(self) -> float | None:
        """Only the selected turn carries a measured change in direction."""
        return self.bend_angle_deg if self.decision == "bend" else None


@dataclass(frozen=True)
class BendEstimate:
    """A supported change of direction within the fitted pion light path.

    The score is the fitted improvement after allowing for extra angular
    freedom and removing the most favorable module contribution. Its size
    is useful for diagnostics. It is not an interaction probability.
    """

    position_cm: tuple[float, float, float]
    entry_cm: tuple[float, float, float]
    path_cm: float
    angle_deg: float
    score: float
    converged: bool


@dataclass(frozen=True)
class EntranceEstimate:
    """Short entrance flash with a measured depth and assumed transverse position.

    x and y are the nominal beam center. Never use these two coordinates
    to measure transverse resolution. The charge-capped and uncapped depth
    estimates are discrete. Contrast and overlap describe the disagreement
    with a longer trajectory. No extra ring is implied.
    """

    position_cm: tuple[float, float, float]
    depth_cm: float
    uncapped_depth_cm: float
    overlap: float
    contrast: float


@dataclass(frozen=True)
class TimedEndpoint:
    """First-track endpoint from incident light, in the reported frame in cm.

    The fitted path has one internal deflection for scattering in water.
    This deflection is not a second hadronic interaction. The fitted length
    can differ from the z displacement. A finite solution can be returned
    at the numerical iteration limit, in which case converged is False.
    """

    position_cm: tuple[float, float, float]
    entry_cm: tuple[float, float, float]
    path_cm: float
    converged: bool
    bend: BendEstimate | None = None
    entrance: EntranceEstimate | None = None


def timed_endpoint(ids, charges, times, incoming, *, search_bend=False) -> TimedEndpoint | None:
    """Fit the incident light separately, preserving all event decisions."""
    from ._solver.vertices.timed_endpoint import locate
    from ._solver.views.radiance_view import PORT

    estimate = locate(ids, charges, times, incoming, search_bend=search_bend)
    if estimate is None:
        return None
    x, y, z = (float(v) for v in PORT)
    turn = estimate.get("bend")
    bend = None
    if turn is not None:
        bend = BendEstimate(
            position_cm=_position_cm(PORT + turn["point"]),
            entry_cm=_position_cm(PORT + turn["entry"]),
            path_cm=float(turn["path_cm"]),
            angle_deg=float(turn["angle_deg"]),
            score=float(turn["score"]),
            converged=bool(turn["converged"]),
        )
    flash = estimate.get("entrance")
    entrance = None
    if flash is not None:
        depth = flash["depth"]
        entrance = EntranceEstimate(
            _position_cm((x, y, z + depth)),
            depth,
            flash["uncapped"],
            flash["overlap"],
            flash["contrast"],
        )
    return TimedEndpoint(
        entrance=entrance,
        bend=bend,
        position_cm=_position_cm((x + estimate["x"], y + estimate["y"], z + estimate["z"])),
        entry_cm=_position_cm((x + estimate["entry_x"], y + estimate["entry_y"], z)),
        path_cm=float(estimate["length"]),
        converged=bool(estimate["converged"]),
    )


@dataclass(frozen=True)
class ProtonEndpoint:
    """Location inferred from proton light when no turn or endpoint was accepted.

    Only 'depth' assumes the beam center for x and y. All depths are relative
    to the entrance. The spread describes variation among the charge templates,
    not a calibrated error bar. The remaining range ends at optical threshold.
    """

    position_cm: tuple[float, float, float]
    method: Literal["beam", "all_pmts", "depth"]
    profile_depth_cm: float
    profile_spread_cm: float
    profile_gain: float
    beam_depth_cm: float | None
    all_pmts_depth_cm: float
    residual_range_cm: float
    near_threshold: bool


def proton_endpoint(path, ranges) -> ProtonEndpoint | None:
    """Choose among measurements made before the tag. Never start a fit here."""
    from ._solver.views.radiance_view import PORT

    if not path or not path.get("charge_moment"):
        return None
    profile = path["charge_moment"]
    mean, spread = profile["depth"], profile["spread"]
    if not all(isfinite(v) for v in (mean, spread, profile["gain"])) or mean <= 0.0:
        return None

    # The range comparison used only light assigned to the incoming proton.
    # The independent interrupted path used every PMT, including silent ones.
    beam = ranges.get("best") if ranges else None
    beam_z = float(beam["xyz"][2] - PORT[2]) if beam else None
    cut = path["cut"]
    cut_z = float(cut["xyz"][2] - PORT[2])
    # Require more support than a diffuse field. Use at least one 3 cm
    # template step when comparing a continuous path with the discrete grid.
    width = max(3.0, spread)
    supported = cut["score"] - path["ambient"]["score"] > log(19.0)
    agrees = supported and abs(cut_z - mean) <= width
    if profile["gain"] <= log(19.0) and not agrees:
        return None

    # An outgoing particle can dominate the assigned ring at the entrance.
    # Further inside, keep the beam trajectory unless it extends well beyond
    # the full light profile. A shorter beam can end amid bright secondaries.
    if mean > 30.0 and beam and 0.0 < beam_z <= mean + 2.0 * width:
        method = "beam"
        point = beam["xyz"]
        remaining = beam["rg"] - beam["cm"]
    elif agrees:
        method = "all_pmts"
        point = cut["xyz"]
        remaining = cut["rg"] - cut["length"]
    else:
        method = "depth"
        point = PORT + (0.0, 0.0, mean)
        remaining = profile["remaining"]

    position = _position_cm(point)
    if not all(isfinite(v) for v in (*position, remaining, cut_z)) or position[2] <= PORT[2]:
        return None
    return ProtonEndpoint(
        position_cm=position,
        method=method,
        profile_depth_cm=mean,
        profile_spread_cm=spread,
        profile_gain=profile["gain"],
        beam_depth_cm=beam_z,
        all_pmts_depth_cm=cut_z,
        residual_range_cm=float(remaining),
        # The last 30 MeV of visible range in the proton table spans 10.8 cm.
        near_threshold=bool(remaining <= 10.8),
    )
