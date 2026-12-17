"""The proton position check must never introduce a ring or an interaction."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wcte_duet import FitResult, Partition, fit_hits
from wcte_duet._solver import detector_profile
from wcte_duet._solver.vertices import proton_trajectory as review
from wcte_duet._solver.views.radiance_view import PORT


@pytest.fixture
def alternatives():
    light = review.Flash(3.0, 9.0, 6.0, 4.0, False)
    path = review.Trajectory(
        np.array([0.0, 0.0, 61.0]),
        np.array([1.0, 2.0, 5.0]),
        5.0,
        8.0,
        18.0,
        9.0,
        10.0,
        6,
        True,
        True,
        0.1,
    )
    return np.array([0.0, 0.0, 60.0]), light, path


def test_resist_one_module_and_natural_tilt(alternatives):
    old, light, path = alternatives
    choose = review._choose
    assert choose(old, "geometry", light, path)[0] == "bend"
    assert choose(old, "geometry", light, replace(path, robust_gain=1.0))[0] == "profile"
    assert (
        choose(old, "geometry", light, replace(path, gain=8.0, robust_gain=7.0, free_gain=5.5))[0]
        != "bend"
    )
    assert choose(old, "geometry", replace(light, contrast=-40.0), path)[0] != "bend"
    assert choose(old, "depth", replace(light, contrast=-1.0), path)[0] == "retained"
    assert (
        choose(old, "geometry", light, replace(path, gain=1.0, robust_gain=0.0))[2] == "supported"
    )
    assert (
        choose(old, "geometry", light, replace(path, gain=1.0, robust_gain=0.0, length_span=2.0))[2]
        == "ambiguous"
    )


@pytest.mark.parametrize("real", [True, False])
def test_frame_and_no_ring_requirement(monkeypatch, real, alternatives):
    old, light, path = alternatives
    origin = np.array([0.0, 0.0, -134.8763]) if real else PORT
    monkeypatch.setattr(detector_profile, "is_data", lambda: real)
    monkeypatch.setattr(review, "_templates", lambda: (np.arange(20),))
    monkeypatch.setattr(review, "flash", lambda *args: replace(light, preferred=True))
    q = np.ones(20)
    p = Partition(q[:, None], 0)
    result = review.review_proton(np.arange(20), q, q, p, origin + old, "depth", 4.0)
    assert result.decision == "entrance" and result.reliability == "ambiguous"
    np.testing.assert_allclose(result.position_cm, origin + [0.0, 0.0, 3.0])
    np.testing.assert_array_equal(p.fractions, q[:, None])
    obj = SimpleNamespace(in_flight=True, timed_endpoint=None, proton_review=result)
    obj.first_vertex = FitResult.first_vertex.fget(obj)
    assert FitResult.axial_position_only.fget(obj)
    obj.in_flight = False
    assert FitResult.first_vertex.fget(obj) is None


def test_no_claim_without_a_measurement_or_on_duplicate_tubes():
    q = np.ones(16)
    p = Partition(q[:, None], 0)
    for ids, previous in [(np.arange(16), None), (np.zeros(16, dtype=int), PORT)]:
        point = review.review_proton(ids, q, q, p, previous, "depth", 4.0)
        assert point.position_cm is None and point.reliability == "unassessed"


@pytest.mark.parametrize("survey", ["simulation", "wcte"])
@pytest.mark.parametrize(
    "kwargs, expected",
    [({}, 4.0), ({"proton_beam_sigma_mrad": None}, 4.0), ({"proton_beam_sigma_mrad": 7.5}, 7.5)],
)
def test_proton_search_defaults(monkeypatch, survey, kwargs, expected):
    """Check the public entry point without changing the process-wide detector."""
    from unittest.mock import patch

    from wcte_duet import api
    from wcte_duet._solver import reconstruction

    class ReachedPositionStage(Exception):
        pass

    monkeypatch.setattr(api, "_configure", lambda detector, mask: None)
    monkeypatch.setattr(reconstruction, "reconstruct", lambda *args, **opts: {})
    with patch.object(api, "interpret", side_effect=ReachedPositionStage) as interpret:
        with pytest.raises(ReachedPositionStage):
            fit_hits([1], [1.0], [0.0], incoming_particle="proton", detector=survey, **kwargs)
    assert interpret.call_args.args[2:] == ("proton", False, "auto", expected)


@pytest.mark.parametrize("value", [0, -2, True, np.nan, np.inf, "5"])
def test_invalid_beam_spread(value):
    with pytest.raises(ValueError, match="proton_beam_sigma"):
        fit_hits([], [], [], incoming_particle="proton", proton_beam_sigma_mrad=value)


def test_short_template_normalization():
    p, d = review.substep_templates(np.array([[3.0, 9.0]]), np.array([3.0]))
    np.testing.assert_array_equal(d, [3, 1, 2, 0])
    np.testing.assert_array_equal(p, [[3, 9], [1, 3], [2, 6], [0, 0]])


def test_proton_gradient_on_both_sides_of_turn():
    pos, _, lookup, *_ = review.medium("proton")
    ids = np.flatnonzero(lookup >= 0)[::17]
    q = np.linspace(0.5, 3.0, len(ids))
    t = 2.0 + np.linalg.norm(pos[lookup[ids]], axis=1) * 0.046
    track = review.ProtonPath(ids, q, t, np.ones_like(q), 63.0, 115.0, 0.004)
    track.release(3)
    x = np.linspace(-0.09, 0.08, len(track.scale))
    _, grad = track.value(x)
    step = 1.0e-6
    numeric = [
        (track.value(x + d)[0] - track.value(x - d)[0]) / (2 * step) for d in step * np.eye(len(x))
    ]
    np.testing.assert_allclose(grad, numeric, rtol=5.0e-5, atol=4.0e-5)
