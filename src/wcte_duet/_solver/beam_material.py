"""Water material functions from wcte/model/bridge_soft_mesh/material.py."""

import numpy as np

MASS = 0.51099895


def stopping(energy, mass):
    gamma = 1 + np.asarray(energy) / mass
    beta2 = 1 - 1 / gamma**2
    bg = np.sqrt(beta2) * gamma
    x = np.log10(bg)
    delta = np.where(
        x < 0.24, 0.0, 2 * np.log(10) * x - 3.5017 + 0.0912 * np.maximum(2.8004 - x, 0.0) ** 3.4773
    )
    transfer = 2 * MASS * beta2 * gamma**2 / (1 + 2 * gamma * MASS / mass + (MASS / mass) ** 2)
    # K in MeV cm²/mol, Z/A in mol/g, rho=1 g/cm³; /10 gives MeV/mm.
    return (
        0.307075
        * 0.55509
        / (10 * beta2)
        * (
            0.5 * np.log(2 * MASS * beta2 * gamma**2 * transfer / (78e-6) ** 2)
            - beta2
            - 0.5 * delta
        )
    )


def scattering_power(energy, mass):
    momentum2 = energy * (energy + 2 * mass)
    beta2 = momentum2 / (energy + mass) ** 2
    # Projected-plane local Gaussian power, not per-step Highland logarithms.
    return 13.6**2 / (beta2 * momentum2 * 360.8)
