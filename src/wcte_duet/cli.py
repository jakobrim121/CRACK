"""Reconstruct WCTE events, verify calibration resources or estimate entry momentum."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .api import fit_hits
from .channels import load_active_pmts
from .integrity import verify_assets
from .momentum import estimate_momentum
from .result import FitResult
from .settings import DEFAULT_MIN_PMTS, DEFAULT_PROTON_BEAM_SIGMA_MRAD
from .storage import load_pulses, save_result


def _detector_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--active-pmts",
        type=Path,
        help="ROOT configuration, text or NPY list of live WCTE channels",
    )
    command.add_argument(
        "--slot-efficiency",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the relative PMT efficiency correction (default on for data)",
    )


def add_fit_options(fit: argparse.ArgumentParser) -> None:
    """Keep the batch example and single-event command on the same defaults."""
    fit.add_argument("--particle", choices=("pion", "proton", "muon"), required=True)
    fit.add_argument("--detector", choices=("simulation", "wcte"), required=True)
    fit.add_argument(
        "--momentum", action="store_true", help="estimate pion or proton momentum at entry"
    )
    _detector_options(fit)
    fit.add_argument("--ids", choices=("wcte", "wcsim"), required=True)
    fit.add_argument(
        "--min-pmts",
        type=int,
        default=DEFAULT_MIN_PMTS,
        help="minimum distinct prompt tubes per ring (default 15)",
    )
    fit.add_argument(
        "--track-merge-angle-deg",
        type=float,
        help="optional turn threshold for optical track hypotheses, in degrees",
    )
    windows = fit.add_mutually_exclusive_group()
    windows.add_argument(
        "--prompt-window-ns",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="fixed interval in ns, bypassing automatic optical reviews",
    )
    windows.add_argument(
        "--prompt-search-ns",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="limit the automatic pion or proton peak search to a trigger interval in ns",
    )
    fit.add_argument(
        "--vertex-mode",
        choices=("auto", "timing", "basic"),
        default="auto",
        help="first-interaction vertex calculation (default auto)",
    )
    fit.add_argument(
        "--proton-beam-sigma-mrad",
        type=float,
        default=DEFAULT_PROTON_BEAM_SIGMA_MRAD,
        help="per-axis proton beam spread in mrad (default %(default)g for both surveys)",
    )


def fit_options(args: argparse.Namespace) -> dict:
    """Read the hardware mask once for all events in this configuration."""
    return dict(
        incoming_particle=args.particle,
        detector=args.detector,
        active_pmt_ids=load_active_pmts(args.active_pmts) if args.active_pmts else None,
        fit_momentum=args.momentum,
        slot_efficiency=args.slot_efficiency,
        pmt_id_space=args.ids,
        min_pmts=args.min_pmts,
        vertex_mode=args.vertex_mode,
        proton_beam_sigma_mrad=args.proton_beam_sigma_mrad,
        track_merge_angle_deg=args.track_merge_angle_deg,
        prompt_search_ns=tuple(args.prompt_search_ns) if args.prompt_search_ns else None,
        prompt_window_ns=tuple(args.prompt_window_ns) if args.prompt_window_ns else None,
    )


def _print_summary(result: FitResult) -> None:
    if result.momentum_requested:
        m = result.momentum
        if m is None:
            print("No entrance momentum estimate.")
        else:
            print(
                f"Entry momentum {m.momentum_mev_c:.2f} MeV/c, kinetic energy {m.kinetic_mev:.2f} MeV, quality {m.quality}."
            )
    if result.info and (result.info.unmapped_pulses or result.info.inactive_pulses):
        print(
            f"Excluded {result.info.unmapped_pulses} unmapped and {result.info.inactive_pulses} inactive pulses."
        )
    if result.in_flight is not None:
        print(
            f"In-flight flag {result.in_flight}. First interaction "
            f"({result.vertex_frame}, cm) {result.first_interaction_cm}."
        )
        if result.elastic_continuation:
            print("The outgoing pion continues after a supported elastic turn.")
    if result.proton_review is not None:
        point = result.proton_review
        print(f"Proton position {point.decision}, reliability {point.reliability}.")
    if result.axial_position_only:
        print(
            "Only the depth was measured. The transverse coordinates are fixed to the beam center."
        )
    if not result.has_ring_support:
        print(f"Only {result.prompt_pmts} distinct prompt PMTs for a minimum of {result.min_pmts}.")
        if result.in_flight:
            print(
                "The interaction flag here has no reconstructed incident ring. Check the beam trigger and readout."
            )
    print(
        f"{result.hadronic.count} hadronic groups, {result.mixed.count} mixed candidates, "
        f"{result.resolved.count} optical images"
    )
    print(
        f"Arc review {result.arc.reason}. Restored {result.charges_pe @ result.arc.restored:.2f} PE."
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m wcte_duet", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="verify detector assets and the numerical engine")
    saved = commands.add_parser("momentum", help="estimate entry momentum from a saved Duet fit")
    saved.add_argument("input", type=Path)
    fit = commands.add_parser("fit", help="reconstruct one event")
    fit.add_argument("--event-id", type=int, default=0, help="metadata only")
    fit.add_argument("input", type=Path)
    fit.add_argument("output", type=Path)
    add_fit_options(fit)
    _detector_options(saved)
    args = parser.parse_args()
    if args.command == "verify":
        print(f"Verified {verify_assets()} files")
        return
    if args.command == "momentum":
        try:
            mask = load_active_pmts(args.active_pmts) if args.active_pmts else None
            estimate = estimate_momentum(
                args.input, active_pmt_ids=mask, slot_efficiency=args.slot_efficiency
            )
        except (ImportError, KeyError, OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(asdict(estimate) if estimate else None, allow_nan=False))
        return
    if args.output.exists():
        parser.error("Choose a new output path to preserve the existing file")
    try:
        result = fit_hits(*load_pulses(args.input), event_id=args.event_id, **fit_options(args))
        save_result(args.output, result)
    except (ImportError, KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    _print_summary(result)
