"""Determine the incident track before assigning an optical continuation."""

import time
import numpy as np

from ..tracks import bond_model
from ..tracks import hinge
from ..selection import inlet_rules
from .entrance_readouts import view


def _nearby_partners(closed, beam):
    """Select brighter, time-compatible partners favoured by both linear tests."""
    if not closed or closed["tag"] != beam:
        return []
    return [
        row
        for row in closed["rows"]
        if row["right"] > row["left"]
        and max(row["logbf"], row["all_logbf"]) < 0.0
        and abs(row["delay"]) < 1.0
        and row["rms"] < 2.0
    ]


def revise(out, particle, times):
    """Resolve early trajectory changes before exposing either particle view."""
    hadronic, mixed = out["focus"], out["full"]
    beam = hadronic["beam_column"]
    if particle == "muon" or out["time_choice"]["changed"] or not beam:
        return hadronic, mixed, {}
    tracks, light = hadronic["groups"], mixed["groups"]
    for key in ("pmt_ids", "input_indices"):
        if not np.array_equal(tracks[key], light[key]):
            raise ValueError(f"Inconsistent {key} between particle views")

    before = tracks["fractions"]
    ids = tracks["pmt_ids"]
    in_flight = out["flux_tag"]["supported"]
    base = out["diagnostics"]["base"]
    start = time.process_time()
    path = hinge.measure(base, particle, times, before, beam) if in_flight else None
    checkpoint = time.process_time()

    # Retain every eligible partner for the nonlinear common-vertex review.
    candidates = _nearby_partners(out["diagnostics"]["focus"].get("closed"), beam)
    pair = None
    if candidates:
        pair = bond_model.measure(
            base, particle, times, before, beam, dict(tag=beam, rows=candidates)
        )

    after, primary, mode = inlet_rules.choose(before, beam, ids, in_flight, path, pair)
    inclusive, tag = inlet_rules.mixed(
        before,
        beam,
        after,
        primary,
        mode,
        light["fractions"],
        mixed["beam_column"],
        tracks["charges"],
        ids,
    )
    if mode:
        hadronic = view(tracks, after, primary)
    if inclusive is not light["fractions"] or tag != mixed["beam_column"]:
        mixed = view(light, inclusive, tag)
    diagnostics = dict(
        kind=mode,
        tested=bool(path),
        rechecked=bool(pair),
        path_cpu=checkpoint - start,
        bond_cpu=time.process_time() - checkpoint,
        turn=path and path[0],
        bond=pair and pair[0],
    )
    return hadronic, mixed, diagnostics


def apply_stage(out, sp, times_ns, automatic) -> None:
    hadronic, mixed, info = (
        revise(out, sp, times_ns) if automatic else (out["focus"], out["full"], {})
    )
    out.update(inlet=hadronic, mixed_inlet=mixed)
    out["diagnostics"]["inlet"] = info
