"""Read an event saved by Duet with NumPy alone."""

import argparse
import json
from pathlib import Path

import numpy as np


def inspect(path: Path) -> None:
    with np.load(path, allow_pickle=False) as event:
        header = json.loads(event["metadata"].item())
        q = event["charges_pe"]
        print(f"Duet {header['version']}   {header['prompt_pmts']} prompt PMTs   {q.sum():.1f} PE")
        print(f"In-flight flag {header['in_flight']}")
        if header.get("momentum_requested"):
            m = header.get("momentum")
            if m is None:
                print("No entrance momentum estimate")
            else:
                print(
                    f"Entry momentum {m['momentum_mev_c']:.2f} MeV/c, kinetic energy {m['kinetic_mev']:.2f} MeV"
                )
                print(f"Momentum quality {m['quality']}, single ring {m['single_ring']}")
        if header.get("elastic_continuation"):
            print("A full-range elastic turn supplied the tag.")
        if not header["has_ring_support"]:
            print("Too few prompt tubes for any ring. Check the trigger and readout.")
        if header["first_interaction_cm"] is not None:
            frame = header.get("vertex_frame") or "unspecified frame"
            print(f"First interaction ({frame}, cm) {header['first_interaction_cm']}")
            review = header.get("proton_review")
            if review:
                print(
                    f"Proton vertex {review['decision']}, {review['reliability']}, "
                    f"beam spread {review['beam_sigma_mrad']} mrad per axis"
                )
            point = header.get("proton_endpoint")
            if point:
                print(f"Proton light endpoint from {point['method']}")
                if point["near_threshold"]:
                    print("The light can end before the collision.")
            if header["axial_position_only"]:
                print("Only z was measured. The beam center supplies x and y.")
        for name in ("hadronic", "mixed", "resolved"):
            shares = event[name]
            np.testing.assert_allclose(shares.sum(axis=1), 1.0, atol=1.0e-8, rtol=0.0)
            charge = q @ shares
            print(f"{name} groups {header[name]['count']}   background {charge[0]:.1f} PE")
        if "inclusive" in event:
            print(f"Restored to analysis {header.get('pion_restored_pe', 0.0):.2f} PE")
            print(f"Additional light for display {header['pion_extra_pe']:.2f} PE")
            np.testing.assert_allclose(event["inclusive"].sum(axis=1), 1.0, atol=1e-8, rtol=0)
        beam = header["hadronic"]["beam_column"]
        if beam:
            fraction = event["hadronic"][:, beam]
            assigned = q * fraction
            print(f"Incident light {assigned.sum():.1f} PE")
            for i in np.argsort(-assigned)[:5]:
                if assigned[i] > 0:
                    print(
                        f"PMT {event['pmt_ids'][i]}   {assigned[i]:.2f} PE   "
                        f"{event['times_ns'][i]:.2f} ns   input row {event['input_indices'][i]}"
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    inspect(parser.parse_args().path)
