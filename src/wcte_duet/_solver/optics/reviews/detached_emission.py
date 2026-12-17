"""Look for a finite secondary at a distinct, causally allowed birth point."""

import numpy as np

from .module_vertices import birth_points


def measured_origins(competition, expect, optical, *, triangulate=False):
    from ..model.search.charge_starts import weighted_quantile
    from ..model.detector.wctering.seeding.coherent_timing import C, N_GROUP
    from ..model.detector.wctering.seeding.geometry import wcte_contains_vertex

    model, event = competition.model, competition.event
    _, slope = model.obs.score(expect, model.ix)
    positive = np.maximum(-slope[model.ix] * expect[model.ix], 0.0)
    clock = event.times_ns - np.median(event.times_ns)
    q = np.minimum(event.charges_pe, 2.0) * positive
    if q.sum() < 9.0:
        return []
    detected = []
    if triangulate:
        from ..model.search.detached_conversion import residual_vertices

        sites = residual_vertices(event, np.clip(positive, 0.07, 2.0), count=5)
        for point in sites:
            travel = (
                1000.0
                * N_GROUP
                * np.linalg.norm(event.pmt_positions_mm * 0.001 - point, axis=1)
                / C
            )
            birth = weighted_quantile(clock - travel, q, [0.5])[0]
            detected.append((point, float(birth)))
    else:
        modes = birth_points(event, model, expect, directional=True)
        detected = [(np.asarray(v) * 0.001, float(t)) for v, t, *_ in modes]
    for geometry in optical:
        if len(geometry["axes"]) == 1:
            continue
        for vertex in geometry["vertices"]:
            v = np.asarray(vertex, float)
            if not wcte_contains_vertex(v) or any(
                np.linalg.norm(v * 0.001 - old) < 0.19 for old, _ in detected
            ):
                continue
            travel = N_GROUP * np.linalg.norm(event.pmt_positions_mm - v, axis=1) / C
            birth = weighted_quantile(clock - travel, q, [0.5])[0]
            detected.append((v * 0.001, float(birth)))
    return detected[:6]
