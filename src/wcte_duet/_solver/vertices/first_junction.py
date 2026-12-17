"""First fitted vertex. Indices belong only to the group view named in the result."""

import numpy as np

PORT = np.array([0.0, -42.476249695, -134.8763])


def distance_cm(vertex):
    return float(np.linalg.norm(np.asarray(vertex) - PORT))


def choose(old, extra):
    if extra and (not old or distance_cm(extra["vertex_cm"]) < distance_cm(old["vertex_cm"])):
        return dict(source="transport", view="inclusive", columns=extra["mixed_columns"], **extra)
    if old:
        return dict(
            source="geometry",
            view="baseline.geometry_q",
            columns=(old["left"], old["right"]),
            **old,
        )
    return None


def first_vertex(result, incoming_particle):
    from ..tracks.scatter_selection import first_candidate

    q = result["baseline"]["geometry_q"]
    sel = first_candidate(q, incoming_particle)
    old = q["turns"][0] if sel and sel["above_limit"] else None
    choice = choose(old, result["additional_first_turn"])
    if choice:
        choice["port_distance_cm"] = distance_cm(choice["vertex_cm"])
    return choice
