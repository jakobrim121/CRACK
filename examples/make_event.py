"""Make a small synthetic input for trying the complete fit without event data.

The toy particle travels along +z at constant speed. We keep direct rays only
and omit scattering, energy loss, electronic noise and delayed light. This is
a test of the input and output conventions, unsuitable for calibration.
"""

import argparse
from importlib.resources import files
from pathlib import Path

import numpy as np


def direct_pulses():
    """Return zero-based WCSim tube IDs, charges in PE and times in ns."""
    table = files("wcte_duet").joinpath("_solver", "tubes_native.tsv")
    with table.open("rb") as source:
        survey = np.loadtxt(source)

    # Use the simulated entrance as the origin. Positions are in cm.
    x, y, z = (survey[:, 3:6] - [0.0, -42.47625, -134.8763]).T
    beta, c = 0.94, 29.9792458
    angle = np.arccos(1.0 / (1.344 * beta))
    radius = np.hypot(x, y)
    distance = radius / np.sin(angle)
    emission = z - radius / np.tan(angle)
    selected = (emission >= 0) & (emission < 70.0)

    # One pulse per illuminated tube, with a small reproducible time spread.
    rng = np.random.default_rng(2079)
    time = emission / (beta * c) + 1.388 * distance / c
    # The survey lists tube numbers from 1. Duet accepts WCSim indices from 0.
    ids = survey[selected, 0].astype(int) - 1
    charge = rng.poisson(3.0, size=len(ids))
    time = time[selected] + rng.normal(0.0, 0.9, size=len(ids))
    hit = charge > 0
    return ids[hit], charge[hit], time[hit]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    ids, pe, ns = direct_pulses()
    with path.open("xb") as out:
        np.savez(out, pmt_ids=ids, charges_pe=pe, times_ns=ns)
    print(f"Wrote {len(ids)} synthetic pulses to {path}")
