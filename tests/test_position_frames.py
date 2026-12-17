"""Check absolute positions against measured PMT coordinates and keep lengths fixed."""

from pathlib import Path

import numpy as np
import pytest

from wcte_duet import vertex
from wcte_duet._solver import detector_profile


def test_translation_matches_every_surveyed_pmt(monkeypatch):
    directory = Path(detector_profile.__file__).parent
    monkeypatch.setattr(detector_profile, "is_data", lambda: True)
    with np.load(directory / "wcte_survey.npz") as survey:
        tubes = survey["native"]
        mapped = 100 * tubes[:, 1].astype(int) + tubes[:, 2].astype(int) - 1
        positions = dict(zip(mapped, tubes[:, 3:6], strict=True))
        assert len(positions) == len(survey["pmt_ids"]) == 1843
        converted = [vertex._position_cm(positions[i]) for i in survey["pmt_ids"]]
        np.testing.assert_allclose(converted, survey["positions_mm"] / 10, rtol=0, atol=1e-10)


@pytest.mark.parametrize("real", [True, False])
def test_all_vertex_types_use_one_frame(monkeypatch, real):
    from wcte_duet._solver.vertices import timed_endpoint
    from wcte_duet._solver.views.radiance_view import PORT

    monkeypatch.setattr(detector_profile, "is_data", lambda: real)
    turn = dict(point=[1, 3, 7], entry=[1, 2, 0], path_cm=7.2, angle_deg=4, score=6, converged=True)
    flash = dict(depth=2, uncapped=3, overlap=0.8, contrast=4)
    fit = dict(
        x=1, y=4, z=12, entry_x=1, entry_y=2, length=12.3, converged=True, bend=turn, entrance=flash
    )
    monkeypatch.setattr(timed_endpoint, "locate", lambda *args, **kwargs: fit)
    result = vertex.timed_endpoint([], [], [], [])
    origin = np.array([0.0, 0.0, -134.8763]) if real else PORT
    position = vertex.first_position(dict(candidate=dict(vertex_cm=PORT, source="geometry")))
    np.testing.assert_allclose(position.position_cm, origin)
    np.testing.assert_allclose(result.position_cm, origin + [1, 4, 12])
    np.testing.assert_allclose(result.entry_cm, origin + [1, 2, 0])
    np.testing.assert_allclose(result.bend.position_cm, origin + [1, 3, 7])
    np.testing.assert_allclose(result.bend.entry_cm, origin + [1, 2, 0])
    np.testing.assert_allclose(result.entrance.position_cm, origin + [0, 0, 2])
    assert result.path_cm == 12.3 and result.bend.path_cm == 7.2
    assert result.entrance.depth_cm == 2 and result.bend.angle_deg == 4
