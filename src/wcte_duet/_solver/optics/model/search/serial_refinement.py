"""Propose a missing charged leg at a local interaction on a fitted path."""

import numpy as np

from .charge_starts import allowed_chord
from ..bridge_soft_mesh.material import material
from ..bridge_soft_mesh.source import raw


def leg_starts(model, point, axis, opening, amp, span, mass):
    chord = allowed_chord(point, axis)
    if chord is None or chord[0] > 1e-5 or chord[1] < 0.012:
        return
    table = material(mass)
    theta = min(opening, np.arccos(1 / table["index"]) - 0.004)
    speed = 1 / (table["index"] * np.cos(theta))
    energy = table["mass"] * (1 / np.sqrt(1 - speed**2) - 1)
    if mass == "electron":
        energy = 25.0 + 0.15 * amp
    energy = np.clip(energy, table["energy"][0] + 1.01, table["energy"][-1])
    middle = float(table["range_at"](energy)) / 1000
    width = np.log(np.deg2rad(1.4))
    thin = np.r_[point, axis, np.zeros(3), middle, 0.0001, width]
    light = model.response * 1000 * raw(model.pos, model.normals, thin, 1, False, mass)[0].sum()
    maximum = table["maximum_range_mm"] / 1000 * (1.0 - 1e-10)
    for extent in (amp / max(light, 1e-8), span):
        length = float(np.clip(extent, 0.01, min(chord[1], maximum * 0.98)))
        ran = min(max(1.002 * length, middle + 0.5 * length), maximum)
        yield np.r_[axis, np.zeros(3), ran, length / ran, width]
