"""A displayed label must reflect all pulses on the PMT."""

import numpy as np
import pytest

from wcte_duet.display import _coordinates, _sum_by_pmt


def test_repeated_pulses_contribute_by_charge():
    ids = np.array([100, 101, 100])
    pulses = np.array([1.0, 2.0, 4.0])
    shares = np.array([[1, 0], [0.5, 0.5], [0, 1]])
    pmts, measured, assigned = _sum_by_pmt(ids, pulses, shares)
    np.testing.assert_array_equal(pmts, [100, 101])
    np.testing.assert_allclose(assigned, [[1, 4], [1, 1]])
    np.testing.assert_allclose(assigned.sum(axis=1), measured)
    assert assigned[0].argmax() == 1


def test_display_rejects_unknown_hardware():
    assert _coordinates(np.array([0, 1, 10518])).shape == (3, 2)
    with pytest.raises(ValueError, match="WCTE PMT IDs"):
        _coordinates(np.array([99999]))
