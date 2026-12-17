"""Compare the fast numerical paths to their direct NumPy definitions."""

import numpy as np

from wcte_duet.api import _configure


def test_accumulation_preserves_order_for_repeated_and_noncontiguous_rows():
    _configure("simulation")
    from wcte_duet._solver.tracks.linked_bend import receiver_derivatives

    rng = np.random.default_rng(94590)
    n_receivers = 59
    ids = rng.integers(0, n_receivers - 1, 487)
    gain = rng.normal(size=len(ids))
    jacobian = rng.normal(size=(len(ids), 15))
    # One receiver has no light. Include the empty and strided cases too.
    for matrix in (jacobian, np.asfortranarray(jacobian)):
        for rows in (slice(None), slice(None, None, 2), slice(0)):
            x, w, values = ids[rows], gain[rows], matrix[rows]
            expected = np.stack(
                [np.bincount(x, weights=w * column, minlength=n_receivers) for column in values.T],
                axis=1,
            )
            np.testing.assert_array_equal(receiver_derivatives(x, w, values, n_receivers), expected)


def test_photon_density_at_and_around_table_knots():
    _configure("simulation")
    from wcte_duet._solver.light.photon_residue import COEF, angular_flux, preset

    rng = np.random.default_rng(5144)
    grid, tables, _ = preset(73.4)
    angles = np.concatenate((grid, np.nextafter(grid, -np.inf), np.nextafter(grid, np.inf)))
    n = len(angles)
    distance = rng.uniform(1.0, 320.0, (4, n))
    projection = distance * rng.uniform(-1.02, 1.02, distance.shape)
    flight = np.array([0.0, 0.0, 6.0, 15.0])
    # Keep the first row exact even for values one float away from a knot.
    distance[0] = 1.0
    projection[0] = angles
    aperture = rng.uniform(0.0, 1.0, distance.shape)
    inside = np.array([True, True, True, False])
    for density in tables[:2]:
        mu = (projection - flight[:, None]) / distance
        expected = COEF * aperture * np.interp(mu, grid, density) / (distance * distance + 100.0)
        expected[~inside] = 0.0
        actual = angular_flux(distance, projection, flight, aperture, inside, grid, density)
        np.testing.assert_array_equal(actual, expected)


def test_gate_derivatives_for_hits_and_silent_tubes():
    """Cover ordinary charge, the upper tail, and timing with charge integrated out."""
    _configure("simulation")
    from .reference_occupancy import likelihood

    hits = np.array([0, -1, 1])
    times = np.array([1.5, 3.0])
    centers = np.array([[1.1], [4.7], [3.3]])
    rates = np.array([[0.22, 0.85], [0.07, 1.4], [0.16, 2.1]])
    width = np.ones(3)
    measured = (
        np.array([0.6, 3.5]),
        2.0,
        np.array([0, 4, 8]),
        np.log([0.42, 0.20, 0.09, 0.01] * 2),
        np.log([0.12, 0.4, 0.18, 0.03]),
    )
    for extra in ((), measured):
        args = (hits, times, -3.0, 5.0, centers, rates, width, 0.18, 0.04, *extra)
        scores, dr, dt = likelihood(*args)
        for actual, expected in zip((scores, dr, dt), likelihood.py_func(*args)):
            np.testing.assert_allclose(actual, expected, atol=1.0e-12)
        # Each row depends on a different tube. Vary one column for all tubes at once.
        step = 1.0e-6
        for matrix, grad in ((rates, dr), (centers, dt)):
            for i in range(matrix.shape[1]):
                original = matrix[:, i].copy()
                matrix[:, i] = original + step
                up = likelihood(*args)[0]
                matrix[:, i] = original - step
                down = likelihood(*args)[0]
                matrix[:, i] = original
                np.testing.assert_allclose(grad[:, i], (up - down) / (2 * step), atol=2.0e-7)


def test_optical_response_tables_can_be_loaded():
    """Exercise the actual table paths, including companion JSON calibrations."""
    _configure("simulation")
    from wcte_duet._solver.optics.reviews.geometry_wall_response import wall
    from wcte_duet._solver.optics.reviews.lickety_dome_field import LicketyDomeField

    _, points, normals, _, _, _, reflectivity = wall()
    assert points.shape == normals.shape
    assert len(points) > 0
    assert np.all((reflectivity >= 0) & (reflectivity <= 1))
    LicketyDomeField()
