"""Test whether a newly localized light source resolves into counted tracks."""

import numpy as np

from .joint_shower_sources import compare_configuration, fit_centers
from ..model.bridge_soft_mesh.material import material
from .optical_calorimeter import energy_yield, sensitivity
from .ridge_cascade import omit
from .simultaneous_turns import point


def compare(choice, leader, proposals):
    if not proposals:
        return []
    trial = max(proposals, key=lambda row: point(row, choice.event))
    if point(trial, choice.event) < point(leader, choice.event) - 2.0 * np.log(
        max(2.0, len(choice.q))
    ):
        return []
    template = trial["_template"]
    path = trial["daughter_path"]
    (column,) = [c for c, (_, p, _) in trial["_ridge_paths"].items() if np.array_equal(path, p)]
    gain = template.intensity_groups[column]
    occupied = np.flatnonzero(template.intensity_groups == gain)
    base = omit(trial, occupied, trial["_ridge_paths"][column][2])
    if base["count"] != leader["count"]:
        return []
    water = material(trial["daughter_particle"])
    energy = water["energy_at"](1000.0 * path[9])
    beta = np.sqrt(max(1.0e-8, 1.0 - (1.0 + energy / water["mass"]) ** -2))
    opening = np.arccos(np.clip(1.0 / (water["index"] * beta), 0.0, 1.0))
    center = path[:3] + 0.5 * path[9] * path[10] * path[3:6]
    geom = dict(
        vertices=[1000.0 * center],
        axes=[path[3:6]],
        lengths_mm=[0.0],
        openings_deg=[np.degrees(opening)],
        widths_deg=[np.degrees(np.exp(path[11]))],
    )
    acceptance, _ = sensitivity(choice.model, geom, 0)
    grid, _, yield_curve = energy_yield()
    expected = trial["_rates"][:, occupied].sum()
    inferred = float(np.interp(expected / max(1.0e-20, acceptance), yield_curve, grid))
    clock = trial["clocks"][template.time_groups[column - 1]] + 500.0 * path[9] * path[10] / (
        beta * 299.792458
    )
    fitted = fit_centers(
        choice, base, [(column, center, path[3:6], inferred, clock)], independent=True
    )
    if fitted is None:
        return []
    competitors = compare_configuration(choice, *fitted)
    for row in competitors:
        row["label"] = "residual_site_" + row["label"]
    return competitors
