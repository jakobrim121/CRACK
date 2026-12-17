"""Optical broadening expected from continuous multiple scattering in water."""

import numpy as np
from ..beam_material import scattering_power

x = (np.arange(12) + 0.5) / 12.0


def tangent_variance(sp, p, end):
    from ..optics.model.bridge_soft_mesh.material import material

    mat = material(sp)
    ran = 1000.0 * p[9]
    L = ran * p[10]
    if L <= 0:
        return 0.0
    # The entrance (exit) tangent minus the chord direction is a stochastic
    # integral with coefficient (1-u) (respectively u) in a linearized track.
    energy = np.asarray([float(mat["energy_at"](max(ran - u * L, mat["margin_mm"]))) for u in x])
    return float(L * np.mean(scattering_power(energy, mat["mass"]) * (x if end else 1.0 - x) ** 2))


def consistent(sp, a, b, left, right, theta):
    # Tilt has two projected components. 2 ln 20 is the nominal 95% radius
    # squared of an isotropic standard Gaussian. Require continuity in opening
    # within two independent 20 mrad optical spreads combined in quadrature.
    if abs(left - right) > np.sqrt(2.0) * 0.020:
        return False
    var = tangent_variance(sp, a, True) + tangent_variance(sp, b, False)
    return theta**2 < 2.0 * np.log(20.0) * var


from .rim_bank import fit_hits as fit_hits
