"""Incoming momentum for a live Duet result or a previously saved reconstruction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import numpy as np
from numpy.typing import ArrayLike

from .settings import DEFAULT_PROTON_BEAM_SIGMA_MRAD, proton_spread

if TYPE_CHECKING:
    from .result import FitResult


@dataclass(frozen=True)
class Momentum:
    """Incident pion or proton at water entry. Length is the visible path in cm.

    quality is an optional diagnostic, independent of the interaction flags.
    The momentum at the first collision requires a separate energy loss estimate.
    """

    momentum_mev_c: float
    kinetic_mev: float
    length_cm: float
    residual_range_cm: float
    diffuse_fraction: float
    effective_pmts: float
    converged: bool
    single_ring: bool
    quality: bool
    slot_efficiency: bool
    all_prompt: bool
    occupancy: bool


def _combine_pulses(ids, charge, time, share):
    """Preserve assigned PE and use one leading time per contributing tube."""
    channels, row = np.unique(ids, return_inverse=True)
    if len(channels) == len(ids):
        # Preserve the ordering used by the original momentum calculation.
        return ids, charge, time, share
    row = row.ravel()
    total = np.bincount(row, weights=charge)
    assigned = np.bincount(row, weights=charge * share)
    fraction = np.divide(assigned, total, out=np.zeros_like(total), where=total > 0)
    first = np.full(len(channels), np.inf)
    np.minimum.at(first, row, np.where(charge * share > 0, time, np.inf))
    first[assigned == 0] = 0.0  # No timing likelihood for an unassigned tube.
    return channels, total, first, fraction


def _saved_inputs(source):
    """Read only the prompt inputs and the incident column. Never unpickle objects."""
    with np.load(source, allow_pickle=False) as event:
        if "metadata" not in event or "hadronic" not in event:
            raise ValueError("Expected a Duet fit saved by save_result, not raw pulses")
        meta = json.loads(event["metadata"].item())
        info = meta.get("event")
        if not info:
            raise ValueError("The saved result lacks detector and beam metadata")
        detector = info["detector"]
        # Legacy output recorded the run label but did not save the channel list.
        # Its label is never used to select calibration constants or guess a mask.
        if detector.startswith("run") and detector[3:].isdigit():
            detector = "wcte"
        beam = meta["hadronic"]["beam_column"]
        fractions = event["hadronic"]
        if fractions.ndim != 2 or not 0 <= beam < fractions.shape[1]:
            raise ValueError("Invalid incoming column in saved result")
        if fractions.shape[1] != 1 + meta["hadronic"]["count"]:
            raise ValueError("Saved hadronic count disagrees with its fractions")
        review = meta.get("proton_review") or {}
        return (
            detector,
            event.get("active_pmt_ids"),
            info["incoming_particle"],
            meta.get(
                "proton_beam_sigma_mrad",
                review.get("beam_sigma_mrad", DEFAULT_PROTON_BEAM_SIGMA_MRAD),
            ),
            meta["min_pmts"],
            meta["hadronic"]["count"] == meta["mixed"]["count"] == beam == 1,
            event["pmt_ids"],
            event["charges_pe"],
            event["times_ns"],
            event.get("before_interior", fractions[:, beam]) if beam else None,
        )


def estimate_momentum(
    source: FitResult | str | Path | BinaryIO,
    *,
    slot_efficiency: bool | None = None,
    all_prompt: bool = False,
    occupancy: bool = False,
    active_pmt_ids: ArrayLike | None = None,
) -> Momentum | None:
    """Fit pion or proton momentum at water entry without repeating the ring search.

    Pass a FitResult or a saved Duet NPZ file. For older data files that lack
    a live-channel mask, supply the full list of active_pmt_ids from acquisition.
    The default uses incident charge and times before any central-light recovery.
    Relative slot efficiency is on for measured data and off for simulation.
    Use False for pulses already equalized with the same correction.

    Only for single rings, all_prompt uses all prompt PE and occupancy uses
    just fired versus empty PMTs and their times. None means no usable beam
    estimate, including a solution outside the tabulated range.
    """
    from ._solver import detector_profile
    from .api import _LOCK, _configure
    from .result import FitResult

    if isinstance(source, FitResult):
        if source.info is None:
            raise ValueError("A fit with detector and beam metadata is required")
        detector, species = source.info.detector, source.info.incoming_particle
        mask = source.active_pmt_ids
        spread, minimum = source.proton_beam_sigma_mrad, source.min_pmts
        single = source.hadronic.count == source.mixed.count == source.hadronic.beam_column == 1
        ids, q, t, share = (
            source.pmt_ids,
            source.charges_pe,
            source.times_ns,
            source.momentum_incoming,
        )
    else:
        detector, mask, species, spread, minimum, single, ids, q, t, share = _saved_inputs(source)
    if species not in ("pion", "proton"):
        raise ValueError("Momentum estimation supports pions and protons")
    if slot_efficiency is not None and not isinstance(slot_efficiency, (bool, np.bool_)):
        raise ValueError("slot_efficiency must be True, False or None")
    if not isinstance(all_prompt, bool) or not isinstance(occupancy, bool):
        raise ValueError("all_prompt and occupancy must be boolean")
    if active_pmt_ids is not None:
        supplied = detector_profile.normalize_ids(active_pmt_ids)
        if mask is not None and not np.array_equal(supplied, mask):
            raise ValueError("The supplied active PMT mask differs from the saved reconstruction")
        mask = supplied
    if all_prompt or occupancy:
        if not single:
            raise ValueError("All-prompt and occupancy modes require one identified incoming ring")
        all_prompt = True
    if share is None or not len(ids):
        return None
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not all(v.shape == ids.shape and np.isfinite(v).all() for v in (q, t, share))
    ):
        raise ValueError("Expected aligned finite prompt pulses and incoming shares")
    if (q < 0).any() or (share < -1e-8).any() or (share > 1 + 1e-8).any():
        raise ValueError("Invalid charge or incoming fraction")
    if isinstance(minimum, bool) or not isinstance(minimum, (int, np.integer)) or minimum < 1:
        raise ValueError("Invalid minimum PMT count")
    q, t = np.asarray(q, dtype=float), np.asarray(t, dtype=float)
    share = np.ones(len(ids)) if all_prompt else np.maximum(np.asarray(share, dtype=float), 0.0)
    ids, q, t, share = _combine_pulses(ids, q, t, share)
    if occupancy:
        q = (q > 0).astype(float)
    if np.count_nonzero(q * share > 0) < minimum:
        return None

    with _LOCK:
        _configure(detector, mask)
        from ._solver.beam.entrance_momentum import fit

        return fit(
            species,
            ids,
            q,
            t,
            share,
            single=single,
            all_prompt=all_prompt,
            occupancy=occupancy,
            correct=detector == "wcte" if slot_efficiency is None else slot_efficiency,
            beam_sigma_mrad=proton_spread(spread),
        )


def consistent(
    assigned: Momentum | None, prompt: Momentum | None, *, tolerance: float = 0.05
) -> bool:
    """Optional cross-check for a beam spectrum of single-ring candidates.

    Pass two results from the same event, first the default and then
    all_prompt=True. Both must be converged. Require that most of the
    all-prompt light is directional and that the momentum estimates agree
    within the given absolute log ratio. No beam setting enters this test.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("The log-ratio tolerance must be finite and positive.")
    if assigned is None or prompt is None:
        return False
    if (
        assigned.all_prompt
        or not prompt.all_prompt
        or prompt.occupancy
        or prompt.slot_efficiency != assigned.slot_efficiency
    ):
        raise ValueError("Pass the assigned and all-prompt charge fits with the same settings.")
    return bool(
        assigned.single_ring
        and prompt.single_ring
        and assigned.quality
        and prompt.converged
        and prompt.diffuse_fraction < 0.50
        and abs(math.log(assigned.momentum_mev_c / prompt.momentum_mev_c)) < tolerance
    )
