"""Uniform emission over the complete water intersection of an oriented line.

The anchor is a coordinate for the line, not a physical emission vertex. Its
location along the line is a redundant coordinate. All emitting intervals are
inside the prism and outside the union of the actual truncated mPMT domes.
Moving endpoint terms are retained analytically before normalization.
"""

import numpy as np
from .geometry import NORMALS as FACES, UPPER
from .water import CENTRES, NORMALS, RADIUS, CUT


def endpoint(t, normal, axis, label):
    """Implicit boundary derivative for the line position c + t*a."""
    denominator = float(normal @ axis)
    if abs(denominator) < 1e-13:
        raise ArithmeticError("Nondifferentiable grazing boundary")
    derivative = -np.asarray(normal) / denominator
    return dict(t=float(t), dc=derivative, da=t * derivative, label=label)


def intervals(c, a, centres=CENTRES, axes=NORMALS, radius=RADIUS, cut=CUT):
    """Segment endpoints and their derivatives in metres, unit axis chart."""
    c = np.asarray(c, float)
    a = np.asarray(a, float)
    velocity = FACES @ a
    margin = UPPER - FACES @ c
    if np.any(margin[abs(velocity) < 1e-13] < -1e-7):
        raise ValueError("Line misses prism")
    lower = [
        endpoint(margin[i] / velocity[i], FACES[i], a, f"prism{i}")
        for i in np.flatnonzero(velocity < -1e-13)
    ]
    upper = [
        endpoint(margin[i] / velocity[i], FACES[i], a, f"prism{i}")
        for i in np.flatnonzero(velocity > 1e-13)
    ]
    lo = max(lower, key=lambda r: r["t"])
    hi = min(upper, key=lambda r: r["t"])
    if hi["t"] <= lo["t"]:
        raise ValueError("No positive water chord")
    blocked = []
    for j, (center, normal) in enumerate(zip(centres, axes)):
        d = c - center
        b = float(d @ a)
        disc = radius * radius - float(d @ d) + b * b
        if disc <= 0:
            continue
        half = np.sqrt(disc)
        left = -b - half
        right = -b + half
        x = endpoint(left, d + left * a, a, f"dome{j}:sphere")
        y = endpoint(right, d + right * a, a, f"dome{j}:sphere")
        vel = float(normal @ a)
        offset = float(normal @ d)
        if abs(vel) < 1e-13:
            if offset <= cut:
                continue
        else:
            plane = endpoint((cut - offset) / vel, normal, a, f"dome{j}:plane")
            if vel > 0:
                x = max((x, plane), key=lambda r: r["t"])
            else:
                y = min((y, plane), key=lambda r: r["t"])
        x = max((x, lo), key=lambda r: r["t"])
        y = min((y, hi), key=lambda r: r["t"])
        if y["t"] > x["t"]:
            blocked.append((x, y))
    blocked.sort(key=lambda pair: pair[0]["t"])
    # Overlapping dome exclusions must be removed once, as their union.
    union = []
    for x, y in blocked:
        if union and x["t"] <= union[-1][1]["t"]:
            union[-1] = (union[-1][0], max((union[-1][1], y), key=lambda r: r["t"]))
        else:
            union.append((x, y))
    water = []
    # Subtract that union from the prism chord, retaining each endpoint's origin.
    start = lo
    for x, y in union:
        if x["t"] > start["t"]:
            water.append((start, x))
        start = max((start, y), key=lambda r: r["t"])
    if hi["t"] > start["t"]:
        water.append((start, hi))
    if not water:
        raise ValueError("No active water on line")
    return water
