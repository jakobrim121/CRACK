"""Secondary readouts of the same measured pre-grouping optical fit."""

from ..sharing.incident_fill import attribution
from .beam_extent import estimate
from ..vertices.end_consensus import consensus


def estimates(ids, q, times, F, tag, beam):
    if not tag or beam == "muon":
        return
    test = attribution(ids, q, times, F, tag, beam)
    if test is None:
        return
    columns, (aff, L, R) = test
    alt = estimate(ids, q, F, tag, beam)["raw"]
    other = alt["peak"]
    return columns[2], dict(
        profile=L,
        peak=other,
        midpoint=0.5 * (L + other),
        agreement=consensus(L, other, F.shape[1] - 1),
        mode=alt["mode"],
        range_cm=R,
        affinity=aff,
    )
