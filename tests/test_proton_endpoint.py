"""Proton positions must use the existing range comparison in one reconstruction."""

from unittest.mock import patch

import numpy as np
import pytest

from wcte_duet._solver.beam import unbroken


def test_proton_moment_against_direct_sum(monkeypatch):
    """Include the empty tube and remove the beam from the ambient estimate."""
    direct = np.array([[1.5, 0.1, 0.3], [2.0, 0.5, 1.0]], dtype=np.float32)
    local_light = direct[:, [1, 2, 0]]
    ranges = np.array([10.0, 23.0])
    lengths = np.array([3.0, 6.0])
    monkeypatch.setattr(unbroken, "library", lambda beam: (direct, None, ranges, lengths))
    monkeypatch.setattr(unbroken, "_proton_light", lambda: local_light)
    pe = np.array([8.0, 1.0, 0.0])
    nearby = pe[[1, 2, 0]]
    floor = 0.02 * pe.mean()
    scores = []
    for signal, projected in zip(direct, local_light, strict=True):
        score = 0.0
        for n, s, background, own in zip(pe, signal, nearby, projected, strict=True):
            null = max(floor, background)
            expected = s + max(floor, background - own)
            score += min(n, 3.0) * np.log(expected / null) - (expected - null)
        scores.append(score)
    weights = np.exp(scores)
    depth = np.average(lengths, weights=weights)
    stats = unbroken.proton_moment(pe, nearby)
    assert stats["depth"] == pytest.approx(depth)
    assert stats["remaining"] == pytest.approx(np.average(ranges - lengths, weights=weights))
    assert stats["spread"] ** 2 == pytest.approx(
        np.average((lengths - depth) ** 2, weights=weights), rel=1e-5
    )
    assert stats["gain"] == pytest.approx(max(scores), abs=1e-5)


def test_same_trajectories_with_and_without_proton_summary():
    """Count every call to the path optimizer, including the ambient alternative."""
    lookup = unbroken.grids("proton")[5]
    ids = np.flatnonzero(lookup >= 0)[::19]
    q = np.linspace(0.5, 2.5, len(ids))
    view = dict(groups=dict(pmt_ids=ids, charges=q))
    times = np.zeros_like(q)

    def trial():
        with patch.object(unbroken, "solve", wraps=unbroken.solve) as solve:
            with unbroken.one_event():
                result = unbroken.measure(view, "proton", times)
                assert unbroken.measure(view, "proton", times) is result
            inputs = [(call.args[3:], call.kwargs) for call in solve.call_args_list]
            return inputs, result

    with patch.object(unbroken, "proton_moment", return_value=None):
        old_calls, (old, old_light) = trial()
    with patch.object(unbroken, "proton_moment", wraps=unbroken.proton_moment) as summary:
        calls, (new, light) = trial()
        summary.assert_called_once()
    assert calls == old_calls and len(calls) > 2
    assert new.pop("charge_moment")["depth"] > 0
    assert old == new
    np.testing.assert_array_equal(old_light, light)


@pytest.fixture
def paths():
    from wcte_duet._solver.views.radiance_view import PORT

    profile = dict(depth=40.0, spread=4.0, gain=11.0, remaining=9.5)
    cut = dict(xyz=PORT + [1.0, 2.0, 42.0], rg=52.0, length=42.2, score=14.0)
    beam = dict(xyz=PORT + [2.0, 3.0, 38.0], rg=103.0, cm=38.3)
    return dict(charge_moment=profile, cut=cut, ambient=dict(score=6.0)), dict(best=beam)


@pytest.mark.parametrize("live", [False, True])
def test_fallback_and_frame(paths, monkeypatch, live):
    from wcte_duet import vertex
    from wcte_duet._solver import detector_profile
    from wcte_duet._solver.views.radiance_view import PORT

    monkeypatch.setattr(detector_profile, "is_data", lambda: live)
    origin = np.array([0.0, 0.0, PORT[2]]) if live else PORT
    path, ranges = paths
    beam = vertex.proton_endpoint(path, ranges)
    assert beam.method == "beam" and not beam.near_threshold
    np.testing.assert_allclose(beam.position_cm, origin + [2, 3, 38])
    assert beam.residual_range_cm == pytest.approx(64.7)
    whole = vertex.proton_endpoint(path, None)
    assert whole.method == "all_pmts" and whole.near_threshold
    np.testing.assert_allclose(whole.position_cm, origin + [1, 2, 42])

    # A long outgoing track must not displace a short entrance signal.
    path["charge_moment"]["depth"] = 4.0
    short = vertex.proton_endpoint(path, ranges)
    assert short.method == "depth" and short.near_threshold
    np.testing.assert_allclose(short.position_cm, origin + [0, 0, 4])
    assert short.profile_depth_cm == 4.0 and short.beam_depth_cm == pytest.approx(38.0)


def test_no_unmeasured_or_invalid_point(paths):
    from wcte_duet.vertex import proton_endpoint

    path, ranges = paths
    assert proton_endpoint(None, None) is None
    assert proton_endpoint({}, ranges) is None
    path["charge_moment"]["gain"] = -2.0
    path["cut"]["score"] = path["ambient"]["score"]
    assert proton_endpoint(path, None) is None
    path["charge_moment"].update(gain=10.0, depth=np.nan)
    assert proton_endpoint(path, ranges) is None


def test_position_is_distinct_from_tag_and_ring_support(paths):
    from types import SimpleNamespace

    from wcte_duet import FitResult, VertexEstimate
    from wcte_duet.vertex import proton_endpoint

    class Result(SimpleNamespace):
        first_vertex = FitResult.first_vertex
        first_interaction_cm = FitResult.first_interaction_cm
        axial_position_only = FitResult.axial_position_only

    path, _ = paths
    path["charge_moment"]["depth"] = 6.0
    point = proton_endpoint(path, None)
    result = Result(
        proton_endpoint=point,
        proton_review=None,
        vertex_candidate=None,
        timed_endpoint=None,
        in_flight=False,
    )
    assert result.first_vertex is None and not result.axial_position_only
    result.in_flight = True
    assert result.first_interaction_cm == point.position_cm and result.axial_position_only
    result.vertex_candidate = VertexEstimate((2.0, 3.0, 4.0), "geometry")
    assert result.first_vertex is result.vertex_candidate and not result.axial_position_only
