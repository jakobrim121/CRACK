"""Optional timing check on isolated hadron candidates. Never alters the K incident."""

from ..views.wavefront_view import readout
from ..views.bracket_view import split
from ..views.incident_view import estimate_column
import numpy as np


def assemble(result, records, *, mode="guardO"):
    w = result["baseline"]
    g = w["groups"]
    b = w["beam_column"]
    F, j = readout(g["fractions"], b, result["secondary_evidence"], records, mode)
    if result["additional_first_turn"]:
        F = split(F, j, result["incident"]["fraction"])
    if j:
        assert np.array_equal(F[:, j], result["incident"]["fraction"])
    groups = dict(
        g, fractions=F, hard_labels=F.argmax(1), shared_charge_pe=F * g["charges"][:, None]
    )
    return dict(
        groups=groups,
        count=F.shape[1] - 1,
        incident=estimate_column(groups, j),
        beam_column=j,
        clock_records=records,
    )
