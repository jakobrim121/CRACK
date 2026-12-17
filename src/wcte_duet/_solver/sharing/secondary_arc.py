"""Test a compact secondary arc without using its brightest module in the cone fit.

The range fits for a hadron and an electron can both fail when the incident
endpoint is poorly localized. Look for an alternative cone centred near the
beam, but let its depth move. This test can protect an existing group. It
never creates a new one or changes the fitted incoming track.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.optimize import least_squares

PITCH_CM = 7.9883
C_CM_PER_NS = 29.9792458
SPEED_INDEX = 1.388
TIME_WIDTH_NS = 1.55


def _unit(v):
    return v / max(np.linalg.norm(v), 1.0e-10)


def _seeds(positions, weights, depth):
    """Use a plane on the direction sphere and the charge-weighted axis."""
    for z in (depth, 0.0, depth / 2.0, depth + 40.0):
        origin = np.array([0.0, 0.0, np.clip(z, 0.0, 280.0)])
        rays = positions - origin
        rays /= np.maximum(1.0, np.linalg.norm(rays, axis=1)[:, None])
        center = np.average(rays, axis=0, weights=weights)
        delta = rays - center
        normal = np.linalg.eigh((delta.T * weights) @ delta)[1][:, 0]
        if normal @ center < 0:
            normal *= -1.0
        for axis in (normal, _unit(center)):
            opening = np.arccos(np.clip(center @ axis, -1.0, 1.0))
            yield np.r_[origin, axis, np.clip(opening, 0.16, 0.75)]


def _residuals(positions, times, clock, point):
    """Return angular residuals in resolution units and time residuals in ns."""
    origin = point[:3]
    axis = point[3:6] / max(1.0e-8, np.linalg.norm(point[3:6]))
    displacement = positions - origin
    distance = np.maximum(0.5, np.linalg.norm(displacement, axis=1))
    angle = np.arccos(np.clip((displacement @ axis) / distance, -1.0, 1.0))
    # A finite aperture and a broad optical width allow a short, bending
    # segment. Use the prompt relativistic flight time to the source.
    width = np.hypot(0.04, 2.7 / distance)
    delay = times - clock - np.linalg.norm(origin) / C_CM_PER_NS
    delay -= SPEED_INDEX * distance / C_CM_PER_NS
    return (angle - point[6]) / width, delay


def _near_beam(origin):
    """Limit extrapolation using the entry spread, angular prior and PMT pitch."""
    x, y, z = origin
    # 3 cm and 0.030 rad are the priors used in the incident trajectory fit.
    sigma = np.sqrt(3.0**2 + (0.030 * z) ** 2 + PITCH_CM**2)
    return bool(
        z > -PITCH_CM and np.hypot(x, y) < 2.0 * sigma and np.hypot(x, z - 134.8763) < 150.0
    )


def coherent(positions, ids, q, times, fractions, depth, clock):
    """Require the configured fractional PMT support independently and predict the withheld module.

    Fractions and the incident clock are the original estimates. Only the
    secondary geometry fit excludes the module. This is a consistency check,
    not a blind validation or an independent estimate of particle species.
    """
    modules = ids // 100
    brightest = np.bincount(modules, weights=q * fractions).argmax()
    omitted = modules == brightest
    keep = (fractions > 0.05) & (q > 0.0) & ~omitted
    if fractions[keep].sum() < minimum_pmts():
        return False
    weights = np.minimum(q, 2.0) * fractions * keep
    if weights.sum() < 5.0:
        return False
    scale = np.sqrt(weights)

    def residuals(point):
        angular, delay = _residuals(positions, times, clock, point)
        # The broad position prior lets an interaction lie upstream of
        # the fitted endpoint. The vector norm removes a scale degeneracy.
        return np.r_[
            (scale * angular)[keep],
            (scale * delay / TIME_WIDTH_NS)[keep],
            10.0 * (np.linalg.norm(point[3:6]) - 1.0),
            (point[2] - depth) / 40.0,
            point[:2] / 40.0,
        ]

    bounds = (
        [-150.0, -93.0, -16.0, -1.5, -1.5, -1.5, 0.16],
        [150.0, 176.0, 285.0, 1.5, 1.5, 1.5, 0.75],
    )
    trials = (
        least_squares(residuals, start, bounds=bounds, loss="soft_l1", f_scale=1.55, max_nfev=40)
        for start in _seeds(positions, weights, depth)
    )
    fit = min(trials, key=lambda result: result.cost)
    if not _near_beam(fit.x[:3]):
        return False
    angular, delay = _residuals(positions, times, clock, fit.x)
    compatible = (np.abs(angular) <= 2.0) & (np.abs(delay) <= 2.0 * TIME_WIDTH_NS)
    support = fractions[compatible & keep].sum()
    prediction = fractions[compatible & omitted].sum()
    return bool(support >= minimum_pmts() and 2.0 * prediction > fractions[omitted].sum())
