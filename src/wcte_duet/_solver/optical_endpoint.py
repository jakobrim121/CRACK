"""Report a missing-light endpoint separately from measured outgoing directions and counts."""

from .tracks.scatter_selection import first_candidate
from .vertices.first_junction import distance_cm
from .views.ranging_view import policies
from .ring_geometry import H, N
import numpy as np


def select(result, beam, trials, mode="natural"):
    if mode not in (
        "simple",
        "keep",
        "profile",
        "natural",
        "full",
        "both",
        "center",
        "axial",
        "agree",
    ):
        raise ValueError(mode)
    if result["first_vertex"]:
        return result["first_vertex"]
    if beam == "muon" or not trials:
        return None
    q = result["baseline"]["geometry_q"]
    flag = first_candidate(q, beam)
    blocked = bool(flag and flag["use_spacing"] and not flag["above_limit"])
    p = policies(trials, blocked).get(mode)
    if p is None:
        return None
    return dict(
        source="endpoint",
        view=None,
        columns=None,
        vertex_cm=p,
        port_distance_cm=distance_cm(p),
        endpoint_rule=mode,
        inside=bool(np.all(N @ p <= H + 1.0e-5)),
        contrast=trials["cost"],
        deficit=trials["deficit"],
    )
