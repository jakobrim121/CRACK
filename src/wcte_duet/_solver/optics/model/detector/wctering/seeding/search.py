"""Generate original, residual and matched optical track hypotheses."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from .config import RingFinderConfig
from .io import prepare_event_arrays
from .hypothesis_bank import fit_hypothesis_bank
from .optical_evidence import fit_bank
from . import optical_seed_fit as optical
from .event_cache import CachedOptimizer, fresh_event_local_cache
from .continuation import (
    guarded_optimizer,
    supplement_bank,
)
from .matched import matched_bank
from wcte_duet._solver.optics.counting import track_counting


def seed_config() -> RingFinderConfig:
    """Apply the event support threshold while keeping the two-cone seed floor."""
    minimum = track_counting.get().min_unique_pmts
    return RingFinderConfig(
        mode="high_purity_one_ring",
        minimum_observable_ring_pmts=minimum,
        minimum_three_ring_pmts=minimum,
    )


def seeded_event(raw, event_id):
    config = seed_config()
    event = prepare_event_arrays(
        event_id,
        raw["raw_pmt_ids"],
        raw["charges"],
        np.asarray(raw["times"], float),
        config=config,
        mapped_pmt_ids=raw.get("pmt_id_space") == "wcte",
        prompt_window_ns=raw.get("prompt_window_ns"),
    )
    if (decimals := raw.get("clock_decimals")) is not None and len(event.times_ns):
        # Apply readout clock precision after the prompt cut, in a relative frame.
        origin = float(np.median(event.times_ns))
        times = np.round(event.times_ns - origin, decimals)
        times[times == 0.0] = 0.0
        timing = dict(event.timing_selection)
        peak = timing["prompt_peak_ns"]
        if peak is None:
            timing["prompt_window_ns"] = [bound - origin for bound in timing["prompt_window_ns"]]
        else:
            peak = float(np.round(peak - origin, decimals))
            timing["prompt_peak_ns"] = peak
            timing["prompt_window_ns"] = [
                peak + timing[side]
                for side in (
                    "lower_offset_from_peak_ns",
                    "upper_offset_from_peak_ns",
                )
            ]
        event = replace(event, times_ns=times, timing_selection=timing)
    times = event.times_ns
    centered = replace(event, times_ns=times - (float(np.median(times)) if len(times) else 0.0))
    inputs = (
        centered.pmt_ids,
        centered.pmt_positions_mm,
        centered.charges_pe,
        centered.times_ns,
    )
    offset = float(np.median(centered.times_ns)) if len(times) else 0.0
    counter_inputs = (*inputs[:3], centered.times_ns - offset)

    with fresh_event_local_cache(), threadpool_limits(limits=1):
        original = fit_hypothesis_bank(
            *counter_inputs,
            config,
            event_id,
            geometry_only=True,
        )
        cached = CachedOptimizer(optical.optical_fit)
        # Residual light supplies additional seed directions before matching.
        base, base_summaries = fit_bank(*inputs, original, optimizer=cached)
        guarded = guarded_optimizer(cached)
        search = SimpleNamespace(
            optical_fit=guarded,
            axis_angles=optical.axis_angles,
            _residual_proposals=optical._residual_proposals,
        )
        residual, residual_summaries = supplement_bank(search, inputs, base, base_summaries)
        matched_base, matched_summary = fit_bank(*inputs, original, optimizer=guarded)
        bank, summaries = matched_bank(search, inputs, matched_base, matched_summary, residual)
        return event, bank
