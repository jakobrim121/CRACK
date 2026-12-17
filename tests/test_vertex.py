"""The public position is a copy of the fit, independent of the tag."""

import numpy as np
import pytest

from wcte_duet import VertexEstimate
from wcte_duet.vertex import first_position


def test_no_position_is_distinct_from_origin():
    assert first_position({}) is None
    assert first_position({"candidate": None, "extended_vertex": None}) is None
    origin = {"source": "endpoint", "vertex_cm": [0, 0, 0]}
    assert first_position({"candidate": origin}) == VertexEstimate((0.0, 0.0, 0.0), "endpoint")


def test_endpoint_without_measured_angle():
    point = np.array([3, -45, -115], dtype=np.float32)
    result = first_position({"candidate": {"source": "endpoint", "vertex_cm": point}})
    point[:] = 0
    assert result == VertexEstimate((3.0, -45.0, -115.0), "endpoint", None)


@pytest.mark.parametrize("method", ("geometry", "transport", "loss", "secondary"))
def test_direction_retained_when_available(method):
    point = [-1.5, -44, 17.5]
    endpoint = {"source": "endpoint", "vertex_cm": point}
    turn = {"source": method, "vertex_cm": point, "angle_deg": np.float32(0.75)}
    result = first_position({"extended_vertex": turn, "candidate": endpoint})
    assert result == VertexEstimate(tuple(point), method, 0.75)


def test_nonfinite_estimates():
    point = {"source": "geometry", "vertex_cm": [1, 2, 3], "angle_deg": np.nan}
    assert first_position({"extended_vertex": point}).angle_deg is None
    point["vertex_cm"][1] = np.nan
    assert first_position({"extended_vertex": point}) is None
