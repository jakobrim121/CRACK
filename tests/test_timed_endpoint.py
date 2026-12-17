"""Analytic and integration checks for the charged-pion light endpoint."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

import wcte_duet


@pytest.fixture(scope="module")
def optical():
    yield import_module("wcte_duet._solver.vertices.timed_endpoint")


def test_module_radius_and_unchanged_raw_coordinates(optical):
    pos, normal, lookup, *_ = optical.water("pion")
    saved = pos.copy()
    p = optical.entrance_positions(pos, normal, lookup, False)
    # All 97 simulated modules in this profile use the in-situ geometry.
    np.testing.assert_allclose(p - saved, (32.5603 - 26.7406) * normal, atol=1.0e-10)
    np.testing.assert_array_equal(pos, saved)
    assert optical.entrance_positions(pos, normal, lookup, True) is pos


def test_bad_simulation_geometry(optical):
    pos, normal, lookup, *_ = optical.water("pion")
    broken = pos.copy()
    broken[0, 1] += 1.0
    with pytest.raises(ValueError, match="module geometry"):
        optical.entrance_positions(broken, normal, lookup, False)


def test_cap_gradient(optical):
    for mu in np.linspace(-0.95, 0.95, 29):
        step = 1.0e-6
        derivative = (optical.acceptance(mu + step)[0] - optical.acceptance(mu - step)[0]) / (
            2 * step
        )
        assert optical.acceptance(mu)[1] == pytest.approx(derivative, abs=2.0e-8)


def test_derivative_and_clock_offset(optical):
    pos, _, lookup, *_ = optical.medium("pion")
    ids = np.flatnonzero(lookup >= 0)[::31]
    q = np.linspace(0.4, 2.7, len(ids))
    times = 17.0 + np.linalg.norm(pos[lookup[ids]], axis=1) * optical.GROUP_INDEX / optical.C
    share = np.ones_like(q)
    model = optical.Emission("pion", ids, q, times, share, 31.0, 120.0, True)
    params = np.linspace(-0.21, 0.16, 12)
    cost, gradient = model.value(params)
    diff = 1.0e-6
    numeric = [
        (model.value(params + step)[0] - model.value(params - step)[0]) / (2 * diff)
        for step in np.eye(12) * diff
    ]
    np.testing.assert_allclose(numeric, gradient, atol=3.0e-5, rtol=5.0e-5)
    other = optical.Emission("pion", ids, q, times + 110.0, share, 31.0, 120.0, True)
    cost2, gradient2 = other.value(params)
    np.testing.assert_allclose(cost2, cost, atol=1.0e-9, rtol=0.0)
    np.testing.assert_allclose(gradient2, gradient, atol=1.0e-9, rtol=0.0)


def test_repeated_channels(optical):
    from wcte_duet._solver.vertices.timed_endpoint import locate

    ids = np.repeat(4, 25)
    assert locate(ids, np.ones(25), np.zeros(25), np.ones(25)) is None


def test_selection_and_fallback():
    old = wcte_duet.VertexEstimate((1.0, 2.0, 3.0), "endpoint")
    new = wcte_duet.TimedEndpoint((4.0, 5.0, 6.0), (0.0, 0.0, 0.0), 8.0, False)
    result = SimpleNamespace(
        vertex_candidate=old,
        timed_endpoint=new,
        proton_endpoint=None,
        proton_review=None,
        in_flight=False,
    )

    class Measurement(SimpleNamespace):
        first_vertex = wcte_duet.FitResult.first_vertex

    result = Measurement(**vars(result))
    get = wcte_duet.FitResult.first_interaction_cm.fget
    assert get(result) is None
    result.in_flight = True
    assert get(result) == new.position_cm
    assert not wcte_duet.FitResult.timing_only_position.fget(result)
    result.timed_endpoint = None
    assert get(result) == old.position_cm
    result.vertex_candidate = None
    assert get(result) is None
    result.timed_endpoint = new
    assert wcte_duet.FitResult.timing_only_position.fget(result)


def test_section_path_gradient(optical):
    """Vary every tangent, yield, clock, position and range parameter."""
    from wcte_duet._solver.vertices.scatter_endpoint import SectionPath

    pos, _, lookup, *_ = optical.medium("pion")
    ids = np.flatnonzero(lookup >= 0)[::19]
    charge = np.linspace(0.5, 3.0, len(ids))
    times = 3.0 + np.linalg.norm(pos[lookup[ids]], axis=1) * optical.GROUP_INDEX / optical.C
    model = SectionPath(ids, charge, times, np.ones_like(charge), 38.0, 90.0)
    p = np.linspace(-0.15, 0.14, len(model.scale))
    _, grad = model.value(p)
    step = 1.0e-6
    numeric = [
        (model.value(p + d)[0] - model.value(p - d)[0]) / (2 * step) for d in step * np.eye(len(p))
    ]
    np.testing.assert_allclose(grad, numeric, atol=4.0e-5, rtol=5.0e-5)


def test_preferred_turn_is_conditional_on_interaction():
    turn = wcte_duet.BendEstimate((1.0, 2.0, 3.0), (0.0, 0.0, 0.0), 3.8, 5.0, 10.0, True)
    end = wcte_duet.TimedEndpoint((4.0, 5.0, 6.0), (0.0, 0.0, 0.0), 9.0, True, turn)
    event = SimpleNamespace(in_flight=True, timed_endpoint=end, vertex_candidate=None)
    selected = wcte_duet.FitResult.first_vertex.fget
    assert selected(event) is turn
    event.in_flight = False
    assert selected(event) is None


def test_calibrated_gradient_has_no_shared_geometry_mutations(optical):
    from wcte_duet._solver.vertices.endpoint_response import calibrate
    from wcte_duet.api import _configure

    _configure("simulation")
    pos, _, lookup, *_ = optical.medium("pion")
    original = pos.copy()
    ids = np.flatnonzero(lookup >= 0)[::29]
    q = np.linspace(0.4, 2.7, len(ids))
    times = 7.0 + np.linalg.norm(pos[lookup[ids]], axis=1) * optical.GROUP_INDEX / optical.C
    model = optical.Emission("pion", ids, q, times, np.ones_like(q), 31.0, 120.0, True)
    x = np.linspace(-0.17, 0.15, len(model.scale))
    assert calibrate(model, x)
    np.testing.assert_array_equal(pos, original)
    assert np.any(model.response[:, 1] != 1)
    step = 1.0e-6
    numeric = [
        (model.value(x + d)[0] - model.value(x - d)[0]) / (2 * step) for d in np.eye(len(x)) * step
    ]
    np.testing.assert_allclose(model.value(x)[1], numeric, atol=4.0e-5, rtol=5.0e-5)


def test_depth_alone_requires_a_tag_and_is_marked():
    class Result(SimpleNamespace):
        first_vertex = wcte_duet.FitResult.first_vertex
        axial_position_only = wcte_duet.FitResult.axial_position_only

    early = wcte_duet.EntranceEstimate((1.0, 2.0, 3.0), 3.0, 4.0, 0.12, 9.0)
    endpoint = wcte_duet.TimedEndpoint(
        (1.0, 2.0, 32.0), (0.0, 0.0, 0.0), 32.0, True, entrance=early
    )
    result = Result(timed_endpoint=endpoint, in_flight=True)
    assert result.first_vertex is early
    assert result.axial_position_only
    result.in_flight = False
    assert result.first_vertex is None
    assert not result.axial_position_only
