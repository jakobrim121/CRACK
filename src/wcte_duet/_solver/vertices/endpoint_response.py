"""Refine a pion endpoint with the simulated optical response of each PMT.

Use the path midpoint to query the measured module geometry once. During
the next minimization the cone moves, while the local spectral moments and
the effective point of entry on each photocathode remain fixed.
"""

import math

import numpy as np

from ..optics.reviews.spectral_tubes import apparatus, sample
from ..views.radiance_view import COEF, PORT
from .timed_endpoint import APERTURE_VARIANCE, C, GROUP_INDEX, PHASE_INDEX, acceptance, medium

# Fine structure constant divided by hbar*c, converting mm to cm.
_PHOTON_SCALE = 10.0 / (137.035999084 * 197.3269804e-6)


def _polarized_light(response, direction):
    """Project the two measured polarization components onto the track."""
    s = response[:, 3:6] @ direction
    p = response[:, 6:9] @ direction
    ss, pp, diagonal = response[:, 9:12].T
    limit = np.sqrt(np.maximum(0.0, ss * pp))
    cross = np.clip(diagonal - 0.5 * (ss + pp), -limit, limit)
    return (ss * s * s + pp * p * p + 2 * cross * s * p) / np.maximum(1.0e-10, s * s + p * p)


def _aperture(response, tangent):
    """Project the symmetric angular covariance onto the cone normal."""
    x, y, z = tangent.T
    xx, xy, xz, yy, yz, zz = response[:, 15:21].T
    return xx * x * x + yy * y * y + zz * z * z + 2.0 * (xy * x * y + xz * x * z + yz * y * z)


def calibrate(model, parameters):
    """Apply spectral corrections to this event's private arrays only."""
    detector = apparatus()
    if detector is None:
        return False
    ids, frames, rings, table, rho, water = detector
    index = medium("pion")[2][ids]
    rays, _, _ = model.rays(parameters)
    center = rays[:, :3].mean(0)
    direction = rays[:, 3:6].mean(0)
    direction /= np.linalg.norm(direction)
    # Remove the free angular offset to obtain the kinematic cone angle.
    angle = rays[:, 6].mean() - (model.initial + model.scale * parameters)[8]
    beta = np.clip(1.0 / (PHASE_INDEX * np.cos(angle)), 0.745, 1.0)
    # Module frames are in mm, centered transversely on the beam.
    vertex_mm = 10.0 * center + [0.0, 0.0, 10.0 * PORT[2]]
    response = sample(vertex_mm, frames, rings, table, rho, water, beta)
    ray = response[:, :3]
    distance = ((model.pos[index] - center) * ray).sum(1)
    incidence = -(model.norm[index] * ray).sum(1)
    area = np.array([acceptance(mu)[0] for mu in incidence])
    cosine = ray @ direction
    tangent = (direction - cosine[:, None] * ray) / np.sqrt(
        np.maximum(1.0e-9, 1.0 - cosine * cosine)
    )[:, None]
    variance = _aperture(response, tangent)
    flux = _polarized_light(response, direction)
    light = _PHOTON_SCALE * flux / np.maximum(1.0e-12, np.sin(response[:, 12]))
    nominal = COEF * area * np.sin(angle) / (distance**2 + 100.0)
    # Normalize over the relevant angular band, including the unhit tubes.
    # Retain the global light-yield calibration of the initial path model.
    active = (response[:, 21] > 0.0) & (distance > 5.0) & (area > 0.04) & (flux > 1.0e-10)
    weights = np.exp(-0.5 * ((np.arccos(np.clip(cosine, -1.0, 1.0)) - angle) / 0.10) ** 2)
    scale = (weights[active] @ light[active]) / max(1.0e-10, weights[active] @ nominal[active])
    if not math.isfinite(scale) or scale <= 1.0e-10:
        return False
    selected = index[active]
    # Blend the geometrical aperture with the sampled illumination. A
    # single ray at the midpoint does not describe the entire finite path.
    fraction = 0.5
    face = center + ray[active] * distance[active, None]
    positions = model.pos.copy()
    positions[selected] += fraction * (face - positions[selected])
    model.pos = positions
    delay = response[active, 14] - distance[active] * GROUP_INDEX / C
    model.obs[selected] -= fraction * delay

    # Columns are angular variance correction, relative area, transverse
    # aperture variance (cm squared), and opening-angle shift (radians).
    table = np.tile([0.0, 1.0, APERTURE_VARIANCE, 0.0], (len(model.obs), 1))
    table[selected, 0] = fraction * (response[active, 13] - model.spectral_variance)
    aperture = np.clip(variance[active] * distance[active] ** 2, 0.2, 25.0)
    table[selected, 2] += fraction * (aperture - APERTURE_VARIANCE)
    table[selected, 3] = fraction * (response[active, 12] - angle)
    gain = np.ones(len(model.obs))
    gain[selected] = np.clip(light[active] / nominal[active], 0.01, 4.0)
    table[:, 1] += fraction * (gain / scale - 1.0)
    model.response = table
    return True


def refine(model, parameters):
    """Confirm a finite solution before replacing the first estimate."""
    if not calibrate(model, parameters):
        return None
    _, seed = model.fit(parameters)
    # The calibrated simulation constrains log yield with a width of 0.05.
    model.prior[9] = 16.0
    point, _ = model.fit(seed)
    return (
        point if all(math.isfinite(point[k]) for k in ("score", "x", "y", "z", "length")) else None
    )
