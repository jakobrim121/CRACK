"""Optional K split review with the all-digit light field. Preserve K as a control."""

import numpy as np
from ..vertices.first_junction import first_vertex
from ..views.junction_view import assemble
from ..views.corroborate_view import check


def apply(result, beam, measurement, mode="competitorsQ"):
    if mode not in ("competitorsQ", "alertQ", "stableQ"):
        raise ValueError(mode)
    if not result["additional_first_turn"]:
        return dict(result, grouping_rule=mode, whole_field=None, split_rejected=False)
    accepted = measurement["direction"] > 0 and measurement["bf"] > (
        np.log(19.0) if mode == "alertQ" else 0.0
    )
    if mode == "stableQ":
        accepted = accepted and measurement["independent"] > 0.0
    if accepted:
        return dict(result, grouping_rule=mode, whole_field=measurement, split_rejected=False)
    out = assemble(result["baseline"], result["secondary_evidence"], None)
    return dict(
        out,
        first_vertex=first_vertex(out, beam),
        grouping_rule=mode,
        whole_field=measurement,
        split_rejected=True,
        range_tests=result["range_tests"],
        range_scan=result["range_scan"],
    )


def review(result, incoming_particle, *, mode="competitorsQ"):
    if result["grouping_rule"] != "newK":
        raise ValueError("Use the default range_junction result")
    q = result["transport"]
    value = check(result["baseline"], incoming_particle, q, "whole") if q else None
    return apply(result, incoming_particle, value, mode)
