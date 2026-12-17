"""Public entry point for a single WCTE event."""

from dataclasses import replace
from threading import RLock
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._solver import detector_profile
from .interpret import interpret
from .momentum import estimate_momentum
from .result import EventInfo, FitResult
from .settings import (
    DEFAULT_MIN_PMTS,
    DEFAULT_PROTON_BEAM_SIGMA_MRAD,
    proton_spread,
    ring_selection,
)

_LOCK = RLock()


def _configure(detector: str, active_pmt_ids: ArrayLike | None = None):
    """Select the detector before loading geometry-dependent kernels."""
    detector_profile.select(detector, active_pmt_ids)
    detector_profile.initialize_engine()


def _pulse_arrays(pmt_ids: ArrayLike, charges_pe: ArrayLike, times_ns: ArrayLike, event_id: int):
    """Validate the event before binding this process to a detector geometry."""
    ids = np.asarray(pmt_ids)
    charges = np.asarray(charges_pe, dtype=float)
    times = np.asarray(times_ns, dtype=float)
    if ids.ndim != 1 or ids.shape != charges.shape or ids.shape != times.shape:
        raise ValueError("Provide three equal-length vectors of PMT IDs, PE and ns")
    if isinstance(event_id, (bool, np.bool_)) or not isinstance(event_id, (int, np.integer)):
        raise ValueError("event_id must be an integer")
    if ids.size and (
        ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max)
    ):
        raise ValueError("PMT IDs must be nonnegative integers")
    if not np.isfinite(charges).all() or np.any(charges < 0) or not np.isfinite(times).all():
        raise ValueError("Require finite times and finite nonnegative charges")
    return ids.astype(np.int64, copy=False), charges, times


def _interval(bounds, name: str) -> tuple[float, float] | None:
    """Normalize optional gate boundaries in the original input clock."""
    if bounds is None:
        return None
    interval = np.asarray(bounds, dtype=float)
    if interval.shape != (2,) or not np.isfinite(interval).all() or interval[1] <= interval[0]:
        raise ValueError(f"{name} needs two finite increasing endpoints")
    return float(interval[0]), float(interval[1])


def _event_info(
    result: FitResult,
    ids,
    charges,
    times,
    *,
    event_id,
    incoming_particle,
    detector,
    pmt_id_space,
    selected_window,
    manual_window,
    prompt_search_ns,
) -> EventInfo:
    """Independently match every returned row to its input pulse and channel."""
    from ._solver.optics.model.detector.wctering.seeding.io import (
        prepare_event_arrays,
    )

    # Account for the reported time interval, even when an earlier
    # auxiliary gate was used internally to propose extra trajectories.
    event = prepare_event_arrays(
        int(event_id),
        ids,
        charges,
        times,
        mapped_pmt_ids=pmt_id_space == "wcte",
        prompt_window_ns=selected_window,
    )
    if not np.array_equal(event.input_indices, result.input_indices) or not np.array_equal(
        event.pmt_ids, result.pmt_ids
    ):
        raise RuntimeError("Prompt pulse indices or PMT mapping differ from the reported fit")
    totals = event.input_accounting
    window = event.timing_selection["prompt_window_ns"]
    return EventInfo(
        event_id=int(event_id),
        incoming_particle=incoming_particle,
        detector=detector,
        pmt_id_space=pmt_id_space,
        prompt_window_ns=tuple(map(float, window)) if window is not None else None,
        manual_window=manual_window,
        prompt_search_ns=prompt_search_ns,
        input_pulses=totals["digitized_records"],
        positive_pulses=totals["finite_positive_records_all_times"],
        unmapped_pulses=totals["missing_mapping_all_time_records"],
        inactive_pulses=totals["inactive_geometry_all_time_records"],
        active_pulses=totals["usable_mapped_active_records_all_times"],
    )


def fit_hits(
    pmt_ids: ArrayLike,
    charges_pe: ArrayLike,
    times_ns: ArrayLike,
    *,
    incoming_particle: Literal["pion", "proton", "muon"],
    detector: Literal["simulation", "wcte"] = "simulation",
    active_pmt_ids: ArrayLike | None = None,
    fit_momentum: bool = False,
    slot_efficiency: bool | None = None,
    pmt_id_space: Literal["wcte", "wcsim"] = "wcte",
    event_id: int = 0,
    prompt_window_ns: tuple[float, float] | None = None,
    prompt_search_ns: tuple[float, float] | None = None,
    min_pmts: int = DEFAULT_MIN_PMTS,
    track_merge_angle_deg: float | None = None,
    vertex_mode: Literal["auto", "timing", "basic"] = "auto",
    proton_beam_sigma_mrad: float | None = DEFAULT_PROTON_BEAM_SIGMA_MRAD,
) -> FitResult:
    """Fit full, calibrated pulse arrays, including delayed pulses when available.

    IDs are WCTE channel numbers by default. Use wcsim for raw simulation
    tube IDs. For measured data set detector="wcte" and pass active_pmt_ids
    from the acquisition configuration, including active tubes with no hits.
    The survey and mask are fixed once per interpreter. Use separate spawned
    processes for parallel events. The event identifier is metadata only.
    Setting a fixed prompt interval bypasses the automatic optical reviews.
    For a pion or proton with a known trigger, prompt_search_ns limits only
    the peak search. It preserves the 15 ns integration and delayed-light tests.

    Set fit_momentum=True for pion or proton momentum at water entry.
    It uses the incident light before any stopping-pion interior recovery.
    Relative slot efficiency is applied by default only to measured data.
    Set slot_efficiency=False for data that already include that correction.

    min_pmts controls the track search and the minimum number of distinct
    prompt PMTs receiving a share of a returned ring. It does not relax the
    independent requirements for light yield, timing and geometry.
    track_merge_angle_deg overrides the optical track search's turn threshold.
    None preserves each stage's native value. An interaction may be supported
    by other evidence even below this angle.

    vertex_mode selects the first-interaction position calculation. The
    default also checks for an earlier turn on eligible simulated pions
    and recovers missing proton positions from the existing beam paths.
    Proton positions get a further entrance and trajectory check with
    an automatic prompt window. Both surveys use the same beam spread of
    4 mrad per transverse axis. The proton momentum fit uses the same value.
    Set proton_beam_sigma_mrad to override it for a different beam.
    Passing None uses the shared default.
    "timing" skips those checks. "basic" skips the timed pion fit as well.
    The choice leaves all charge partitions and event flags unchanged.
    """
    ids, charges, times = _pulse_arrays(pmt_ids, charges_pe, times_ns, event_id)
    if incoming_particle not in ("pion", "proton", "muon"):
        raise ValueError("Choose pion, proton or muon")
    if pmt_id_space not in ("wcte", "wcsim") or (detector == "wcte" and pmt_id_space != "wcte"):
        raise ValueError("Use WCTE IDs for measured data and WCTE or WCSim IDs for simulation")
    if vertex_mode not in ("auto", "timing", "basic"):
        raise ValueError("Choose auto, timing or basic for vertex_mode")
    proton_beam_sigma_mrad = proton_spread(proton_beam_sigma_mrad)
    if not isinstance(fit_momentum, bool):
        raise ValueError("fit_momentum must be boolean")
    if fit_momentum and incoming_particle == "muon":
        raise ValueError("Momentum estimation supports pions and protons")
    if slot_efficiency is not None and (
        not fit_momentum or not isinstance(slot_efficiency, (bool, np.bool_))
    ):
        raise ValueError("Use a boolean slot_efficiency only with fit_momentum=True")
    if prompt_search_ns is not None and (
        prompt_window_ns is not None or incoming_particle == "muon"
    ):
        raise ValueError("prompt_search_ns requires an automatic pion or proton fit")
    prompt_search_ns = _interval(prompt_search_ns, "prompt_search_ns")
    prompt_window_ns = _interval(prompt_window_ns, "prompt_window_ns")

    # The optical kernels cache geometry on import. Configure it before
    # loading reconstruction and keep the same mask throughout this event.
    with _LOCK, ring_selection(min_pmts, track_merge_angle_deg):
        _configure(detector, active_pmt_ids)
        from ._solver.reconstruction import reconstruct

        output = reconstruct(
            ids,
            charges,
            times,
            incoming_particle=incoming_particle,
            event_id=event_id,
            pmt_id_space=pmt_id_space,
            prompt_window_ns=prompt_window_ns,
            prompt_search_ns=prompt_search_ns,
        )
        result = interpret(
            output,
            times,
            incoming_particle,
            prompt_window_ns is not None,
            vertex_mode,
            proton_beam_sigma_mrad,
        )
        info = _event_info(
            result,
            ids,
            charges,
            times,
            event_id=event_id,
            incoming_particle=incoming_particle,
            detector=detector,
            pmt_id_space=pmt_id_space,
            selected_window=output["time_choice"]["selected"],
            manual_window=prompt_window_ns is not None,
            prompt_search_ns=prompt_search_ns,
        )
        result = replace(
            result,
            info=info,
            active_pmt_ids=detector_profile.active_ids(),
            proton_beam_sigma_mrad=proton_beam_sigma_mrad,
            momentum_requested=fit_momentum,
            min_pmts=int(min_pmts),
            track_merge_angle_deg=(
                float(track_merge_angle_deg) if track_merge_angle_deg is not None else None
            ),
        )
        if fit_momentum:
            momentum = estimate_momentum(result, slot_efficiency=slot_efficiency)
            result = replace(result, momentum=momentum)
        return result
