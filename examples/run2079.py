"""Read the single detector event shipped with the tutorial.

The trigger interval and calibration belong to this excerpt only. For a new
run, use its trigger association, charge calibration and Configuration tree.
"""

from pathlib import Path

import awkward as ak
import numpy as np
import uproot

DATA = Path(__file__).resolve().parent / "data"


def load_example():
    """Return WCTE IDs, PE, times in ns, live IDs and the original event number."""
    fields = [
        "event_number",
        "hit_mpmt_slot_ids",
        "hit_pmt_position_ids",
        "hit_pmt_charges",
        "hit_pmt_calibrated_times",
        "hit_pmt_readout_mask",
    ]
    with uproot.open(DATA / "wcte_run2079_entry15.root") as source:
        tree = source["WCTEReadoutWindows"]
        event = tree.arrays(fields, entry_stop=1, library="ak")[0]

    slot = ak.to_numpy(event.hit_mpmt_slot_ids).astype(np.int64)
    position = ak.to_numpy(event.hit_pmt_position_ids).astype(np.int64)
    adc = ak.to_numpy(event.hit_pmt_charges).astype(float)
    time_ns = ak.to_numpy(event.hit_pmt_calibrated_times).astype(float)
    good = ak.to_numpy(event.hit_pmt_readout_mask) == 0
    good &= (slot >= 0) & (position >= 0) & (position < 19)

    # This wide trigger selection is upstream of Duet's prompt search.
    good &= (time_ns >= 1972.915) & (time_ns < 2372.915)
    ids = 100 * slot[good] + position[good]
    charge_pe = adc[good] / 143.0

    # The ROOT excerpt has no Configuration tree. Its companion survey
    # contains all live channels, including receivers with zero signal.
    with np.load(DATA / "run2079_geometry.npz", allow_pickle=False) as survey:
        active_ids = survey["pmt_ids"]
    return ids, charge_pe, time_ns[good], active_ids, int(event.event_number)
