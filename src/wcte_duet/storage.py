"""Portable event files. Arrays and a JSON header can be read with NumPy alone."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .result import FitResult


def load_pulses(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one event from an NPZ, retaining the original channel numbers."""
    with np.load(path, allow_pickle=False) as pulses:
        for ids, q, t in (
            ("pmt_ids", "charges_pe", "times_ns"),
            ("raw_pmt_ids", "charges", "times"),
        ):
            if {ids, q, t}.issubset(pulses):
                return pulses[ids], pulses[q], pulses[t]
    raise ValueError("Expected pmt_ids, charges_pe and times_ns")


def save_result(path: str | Path, result: FitResult) -> None:
    """Write numeric arrays with a scalar JSON header. No pickled Python objects."""
    from . import __version__

    before_support = result.before_support if result.before_support is not None else result.mixed
    metadata = {
        "version": __version__,
        "event": asdict(result.info) if result.info is not None else None,
        "prompt_pmts": result.prompt_pmts,
        "has_ring_support": result.has_ring_support,
        "decay_path_cm": result.decay_path_cm,
        "min_pmts": result.min_pmts,
        "momentum_requested": result.momentum_requested,
        "momentum": asdict(result.momentum) if result.momentum is not None else None,
        "proton_beam_sigma_mrad": result.proton_beam_sigma_mrad,
        "vertex_mode": result.vertex_mode,
        "vertex_frame": result.vertex_frame,
        "first_vertex_type": type(result.first_vertex).__name__ if result.first_vertex else None,
        "track_merge_angle_deg": result.track_merge_angle_deg,
        "first_interaction_cm": result.first_interaction_cm,
        "timed_endpoint": asdict(result.timed_endpoint) if result.timed_endpoint else None,
        "proton_endpoint": asdict(result.proton_endpoint) if result.proton_endpoint else None,
        "proton_review": asdict(result.proton_review) if result.proton_review else None,
        "axial_position_only": result.axial_position_only,
        "timing_only_position": result.timing_only_position,
        "negative_pion_excess": result.negative_pion_excess,
        "vertex_candidate": asdict(result.vertex_candidate) if result.vertex_candidate else None,
        "incoming_forward_fraction": result.incoming_forward_fraction,
        "incoming_forward_consistent": result.incoming_forward_consistent,
        "incoming_charge_pe": result.incoming_charge_pe,
        "in_flight": result.in_flight,
        "elastic_continuation": result.elastic_continuation,
        "has_prompt_hits": result.has_prompt_hits,
        "in_flight_reviewed": result.in_flight_reviewed,
        "prior_scatter_scores": result.prior_scatter_scores,
        "in_flight_strict": result.in_flight_strict,
        "shifted_prompt": result.shifted_prompt,
        "decay_candidate": result.decay_candidate,
        "decay_basis": result.decay_basis,
        "decay_split_support": result.decay_split_support,
        "decay_split": result.decay_split,
        "companion_action": result.companion_action,
        "optical_refinements": result.optical_refinements,
        "optical_action": result.optical_action,
        "before_support_column": before_support.beam_column,
        "companion_column": result.companion_column,
        "decay_without_scatter_candidate": result.decay_without_scatter_candidate,
        "sources": result.sources,
        "arc": {k: v for k, v in asdict(result.arc).items() if k != "restored"},
        "pairs": [asdict(pair) for pair in result.pairs],
    }
    arrays = {
        "pmt_ids": result.pmt_ids,
        "charges_pe": result.charges_pe,
        "times_ns": result.times_ns,
        "before_support": before_support.fractions,
        "input_indices": result.input_indices,
        "restored_fractions": result.arc.restored,
    }
    if result.before_interior is not None:
        arrays["before_interior"] = result.before_interior
        metadata["pion_restored_pe"] = float(result.charges_pe @ result.pion_restored)
    if result.pion_extra is not None:
        arrays["pion_extra"] = result.pion_extra
        metadata["pion_extra_pe"] = float(result.charges_pe @ result.pion_extra)
    if result.active_pmt_ids is not None:
        arrays["active_pmt_ids"] = result.active_pmt_ids
    if result.decay_muon_fraction is not None:
        arrays["decay_muon_fraction"] = result.decay_muon_fraction
    for name in (
        "hadronic",
        "inclusive",
        "decay_only_alternative",
        "unreviewed_hadronic",
        "before_charge_balance",
        "original_mixed",
        "mixed",
        "resolved",
    ):
        if name == "inclusive" and result.pion_extra is None:
            continue
        partition = getattr(result, name)
        if partition is None:
            continue
        arrays[name] = partition.fractions
        metadata[name] = {
            "beam_column": partition.beam_column,
            "count": partition.count,
            "pmt_counts": partition.pmt_counts(result.pmt_ids).tolist(),
        }
    encoded = json.dumps(metadata, allow_nan=False, sort_keys=True)
    with Path(path).open("xb") as output:
        np.savez_compressed(output, metadata=encoded, **arrays)
