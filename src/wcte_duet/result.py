"""Public event summary, pulse assignments and first-interaction diagnostics."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .continuity import ArcReview
from .momentum import Momentum
from .readout import HitShares, Partition
from .resolution import PairReview
from .settings import DEFAULT_MIN_PMTS, DEFAULT_PROTON_BEAM_SIGMA_MRAD
from .support import SHARE_EPSILON
from .vertex import (
    BendEstimate,
    EntranceEstimate,
    ProtonEndpoint,
    ProtonReview,
    TimedEndpoint,
    VertexEstimate,
)


@dataclass(frozen=True)
class EventInfo:
    """Which calibrated input records could enter the fit.

    A pulse outside the prompt interval is distinct from prompt background.
    The stored interval is in the original input clock, with an exclusive
    upper edge. Unmapped and inactive counts include all positive pulses.
    """

    event_id: int
    incoming_particle: str
    detector: str
    pmt_id_space: str
    prompt_window_ns: tuple[float, float] | None
    manual_window: bool
    input_pulses: int
    positive_pulses: int
    unmapped_pulses: int
    inactive_pulses: int
    active_pulses: int
    prompt_search_ns: tuple[float, float] | None = None


@dataclass(frozen=True)
class FitResult:
    """All partitions refer to the same prompt pulses in input_indices order.

    Use hadronic for incident-track analysis, mixed for particle hypotheses,
    and resolved for a display of separately supported light patterns.
    The arrays are alternative descriptions of the same PE. An optical
    beam column can include post-scatter light. Use incoming to measure
    the pre-interaction track and mixed_incoming for the older mixed tag.
    """

    input_indices: NDArray
    pmt_ids: NDArray
    charges_pe: NDArray
    times_ns: NDArray
    hadronic: Partition
    original_mixed: Partition
    mixed: Partition
    resolved: Partition
    sources: tuple[tuple[int, ...], ...]
    arc: ArcReview
    pairs: tuple[PairReview, ...]
    in_flight: bool | None
    in_flight_strict: bool | None
    shifted_prompt: bool
    # True when a delayed flash agrees with a physically allowed pion
    # decay trajectory and a stopping position. False means insufficient
    # evidence. None denotes a run without an automatic pion decay test.
    decay_candidate: bool | None = None
    unreviewed_hadronic: Partition | None = None
    companion_action: str = "unchanged"
    companion_column: int = 0
    decay_split_support: float | None = None
    decay_split: bool = False
    optical_refinements: tuple[int, ...] = ()
    before_support: Partition | None = None
    optical_action: str = "unchanged"
    decay_basis: Literal["close", "compatible_endpoints"] | None = None

    # This optional review compares a scatter followed by a pion decay
    # with a lone decay. Preserve both existing flags for paired studies.
    prior_scatter_scores: tuple[float, float] | None = None
    decay_only_alternative: Partition | None = None
    incoming_forward_fraction: float | None = None
    vertex_candidate: VertexEstimate | None = None

    # Optional simulation diagnostic. Use only for a known negative-pion beam.
    negative_pion_excess: bool | None = None
    before_charge_balance: Partition | None = None
    timed_endpoint: TimedEndpoint | None = None
    min_pmts: int = DEFAULT_MIN_PMTS
    track_merge_angle_deg: float | None = None

    vertex_mode: Literal["auto", "timing", "basic"] = "auto"

    info: EventInfo | None = None
    decay_path_cm: float | None = None
    decay_muon_fraction: NDArray | None = None
    # True only when a full-range elastic turn supplied the standard tag.
    elastic_continuation: bool = False
    proton_endpoint: ProtonEndpoint | None = None
    proton_review: ProtonReview | None = None

    # Hardware exposure includes channels with zero PE. A saved real-data
    # result needs this mask to reproduce its momentum fit.
    active_pmt_ids: NDArray | None = None
    proton_beam_sigma_mrad: float = DEFAULT_PROTON_BEAM_SIGMA_MRAD
    momentum_requested: bool = False
    momentum: Momentum | None = None
    # Preserve the measured fractions that entered momentum estimation.
    # Adding an interior selected with a range hypothesis can bias that range.
    before_interior: NDArray | None = None
    pion_extra: NDArray | None = None

    @property
    def momentum_incoming(self) -> NDArray | None:
        """Incoming shares before the optional recovery of central light."""
        return self.incoming if self.before_interior is None else self.before_interior

    @property
    def pion_restored(self) -> NDArray | None:
        """Fraction already recovered in the analysis ring on each pulse."""
        if self.before_interior is None:
            return None
        return self.incoming - self.before_interior

    @property
    def inclusive(self) -> Partition:
        """Hadronic partition including candidate light down to optical threshold.

        Use this for a display of a stopping track. The analysis and momentum
        readouts keep the more restrictive incident definition.
        """
        if self.pion_extra is None:
            return self.hadronic
        fractions = self.hadronic.fractions.copy()
        fractions[:, 0] -= self.pion_extra
        fractions[:, self.hadronic.beam_column] += self.pion_extra
        return Partition(fractions, self.hadronic.beam_column)

    @property
    def vertex_frame(self) -> Literal["WCTE", "WCSim"] | None:
        """Cartesian frame of every position in this result, in centimetres."""
        if self.info is None:
            return None
        return "WCTE" if self.info.detector == "wcte" else "WCSim"

    @property
    def prompt_pmts(self) -> int:
        """Number of distinct channels selected in the prompt window."""
        return int(np.unique(self.pmt_ids).size)

    @property
    def has_ring_support(self) -> bool:
        """Can the prompt pulses meet the minimum for even one ring?

        The separate interaction test can detect a loss of light without
        finding a ring. Include these cases explicitly in efficiency studies.
        """
        return self.prompt_pmts >= self.min_pmts

    def hits(
        self,
        column: int,
        *,
        view: Literal["hadronic", "mixed", "resolved", "inclusive"] = "hadronic",
    ) -> HitShares:
        """Get assigned PE and times for a one-based ring, or zero for background."""
        if view not in ("hadronic", "mixed", "resolved", "inclusive"):
            raise ValueError("Choose hadronic, mixed, resolved or inclusive")
        part = getattr(self, view)
        if (
            isinstance(column, (bool, np.bool_))
            or not isinstance(column, (int, np.integer))
            or not 0 <= column <= part.count
        ):
            raise IndexError(f"Choose a column from 0 through {part.count}")
        fraction = part.fractions[:, column]
        keep = fraction > SHARE_EPSILON
        return HitShares(
            input_indices=self.input_indices[keep],
            pmt_ids=self.pmt_ids[keep],
            charges_pe=self.charges_pe[keep] * fraction[keep],
            times_ns=self.times_ns[keep],
            fractions=fraction[keep],
        )

    @property
    def first_vertex(
        self,
    ) -> (
        EntranceEstimate
        | BendEstimate
        | TimedEndpoint
        | VertexEstimate
        | ProtonEndpoint
        | ProtonReview
        | None
    ):
        """Preferred first-interaction measurement, with its own fit diagnostics."""
        if not self.in_flight:
            return None
        if self.timed_endpoint is not None:
            return self.timed_endpoint.bend or self.timed_endpoint.entrance or self.timed_endpoint
        if self.proton_review is not None and self.proton_review.position_cm is not None:
            return self.proton_review
        return self.vertex_candidate or self.proton_endpoint

    @property
    def first_interaction_cm(self) -> tuple[float, float, float] | None:
        """Position for a standard positive interaction, if it was measurable.

        Prefer timing for pions and the reviewed position for protons.
        ProtonEndpoint can supply a missing position, including depth-only
        estimates. No position alone establishes a collision.
        """
        point = self.first_vertex
        return point.position_cm if point else None

    @property
    def axial_position_only(self) -> bool:
        """True if the depth was measured while x and y are the nominal beam center."""
        point = self.first_vertex
        if isinstance(point, ProtonReview):
            return point.decision == "entrance"
        return isinstance(point, EntranceEstimate) or (
            isinstance(point, ProtonEndpoint) and point.method == "depth"
        )

    @property
    def timing_only_position(self) -> bool:
        """Flag the additional, lower-resolution sample for efficiency studies."""
        return self.timed_endpoint is not None and self.vertex_candidate is None

    @property
    def incoming_forward_consistent(self) -> bool | None:
        """Does most of the assigned light agree with a straight incoming track?

        False suggests reviewing the initial charge. The interaction decision
        stays independent. None means the geometric check is unavailable.
        """
        fraction = self.incoming_forward_fraction
        return None if fraction is None else fraction > 0.5

    @property
    def has_prompt_hits(self) -> bool:
        """False if no selected PMT pulse can establish a beam interaction."""
        return bool(self.input_indices.size)

    @property
    def in_flight_reviewed(self) -> bool | None:
        """Standard in-flight tag after the optional prior-scatter test."""
        if self.in_flight is None:
            return None
        return self.in_flight and self.decay_only_alternative is None

    @property
    def decay_without_scatter_candidate(self) -> bool | None:
        """Return the intersection of decay evidence and no standard scatter tag.

        A previous hadronic interaction is possible even in this sample.
        Do not subtract every decay from the interaction numerator.
        """
        if self.decay_candidate is None or self.in_flight is None:
            return None
        return self.decay_candidate and not self.in_flight

    @property
    def incoming(self) -> NDArray | None:
        """Fractions attributed to the incoming track before its first interaction."""
        tag = self.hadronic.beam_column
        return self.hadronic.fractions[:, tag] if tag else None

    @property
    def mixed_incoming(self) -> NDArray | None:
        """Incident estimate in the mixed fit before optical continuation."""
        tag = self.original_mixed.beam_column
        return self.original_mixed.fractions[:, tag] if tag else None

    @property
    def incoming_charge_pe(self) -> float | None:
        """Uncapped incident-track PE for a first-interaction analysis."""
        incoming = self.incoming
        return None if incoming is None else float(self.charges_pe @ incoming)
