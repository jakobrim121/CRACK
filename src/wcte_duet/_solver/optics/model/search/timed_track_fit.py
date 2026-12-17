"""Refit physical tracks with charge and the first arrival in one objective."""

import numpy as np

from .joint_prompt_fit import wavefront
from ..bridge_soft_mesh.material import material
from ..bridge_soft_mesh.source import trajectory
from ..detector.wctering.seeding.coherent_timing import C, N_PHASE


def interval_flight(event, path, mass):
    """Approximate each charged arc by its midpoint tangent for the refit."""
    water = material(mass)
    position, axis, dp, da = trajectory(path, np.array([0.5]))
    length = 1000.0 * path[9] * path[10]
    d_length = np.zeros(12)
    d_length[9:11] = (1000.0 * path[10], 1000.0 * path[9])
    d_range = np.zeros(12)
    d_range[9] = 1000.0
    phases = np.array([0.0, 0.5, 1.0])
    remaining = 1000.0 * path[9] - phases * length
    energies = water["energy_at"](remaining)
    gamma = 1.0 + energies / water["mass"]
    beta_squared = 1.0 - gamma**-2
    beta = np.sqrt(np.maximum(beta_squared, 1e-8))
    slope = water["energy_at"](remaining, 1) / water["mass"] / (gamma**3 * beta)
    slope[beta_squared <= 1e-8] = 0.0
    d_beta = slope[:, None] * (d_range - phases[:, None] * d_length)
    # The Cherenkov angle is allowed to approach zero for a weak tail.
    # The floor keeps the approximate wavefront finite at threshold.
    cosine = np.clip(1.0 / (N_PHASE * beta[1]), 0.001, np.cos(0.08))
    opening = np.arccos(cosine)
    d_angle = (
        cosine / (beta[1] * np.sin(opening)) * d_beta[1] if cosine < np.cos(0.08) else np.zeros(12)
    )
    optic = np.empty(9)
    optic[:3] = position[0] / 1000.0
    optic[3:6] = axis[0]
    optic[6:] = (length / 1000.0, opening, path[11])
    jac = np.vstack([dp[0] / 1000.0, da[0], d_length / 1000.0, d_angle, np.eye(12)[11]])
    arrival, d_arrival = wavefront(event.pmt_positions_mm, optic)
    # Trapezoidal speed integration. The separate final check restores
    # arclength, spectral and slowing-tail timing moments.
    beta_inverse = 1.0 / beta
    d_inverse = -d_beta / beta[:, None] ** 2
    weights = np.array([[0.25, 0.25, 0.0], [0.25, 0.50, 0.25]]) / C
    flight = length * (weights @ beta_inverse)
    derivative = (weights @ beta_inverse)[:, None] * d_length + length * (weights @ d_inverse)
    return arrival + flight[0], d_arrival @ jac + derivative[0], flight[1], derivative[1]
