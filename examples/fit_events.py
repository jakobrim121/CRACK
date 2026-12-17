"""Fit one NPZ per event. Reuse one detector and compiled kernels for the entire batch."""

import argparse
from pathlib import Path

from wcte_duet import fit_hits, load_pulses, save_result
from wcte_duet.cli import add_fit_options, fit_options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    add_fit_options(parser)
    args = parser.parse_args()
    try:
        options = fit_options(args)
    except (ImportError, KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))

    outputs = [args.out / (path.stem + ".fit.npz") for path in args.files]
    if len(set(outputs)) != len(outputs):
        parser.error("Input files must have distinct stems")
    for source, target in zip(args.files, outputs):
        if not source.is_file() or target.exists():
            parser.error(f"Check the input and choose an unused output path for {source}")
    args.out.mkdir(parents=True, exist_ok=True)
    for index, (source, target) in enumerate(zip(args.files, outputs)):
        # Replace index with the experiment's event number when available.
        result = fit_hits(*load_pulses(source), event_id=index, **options)
        save_result(target, result)
        n = result.hadronic.beam_column
        incoming = "no incident ring"
        if n:
            hits = result.hits(n)
            incoming = f"incident charge {hits.charges_pe.sum():.1f} PE"
        if result.momentum_requested:
            m = result.momentum
            incoming += f"   {m.momentum_mev_c:.2f} MeV/c" if m else "   no momentum estimate"
        print(
            f"{source.name}   {result.prompt_pmts} prompt PMTs   {incoming}   "
            f"in flight {result.in_flight}   mixed rings {result.mixed.count}",
            flush=True,
        )


if __name__ == "__main__":
    main()
