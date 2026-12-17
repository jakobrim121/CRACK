"""Simple cases for the incident-light diagnostic."""

import numpy as np
import pytest

from wcte_duet.entry import forward_fraction


def test_partial_assignment_and_saturated_pulse():
    xyz = np.array([[0, 0, 100], [0, 0, -100], [0, 100, 0]])
    charges = np.array([100.0, 2.0, 1.0])
    share = np.array([0.5, 0.25, 0.0])
    assert forward_fraction(xyz, charges, share) == pytest.approx(2.0 / 3.0)
    np.testing.assert_array_equal(charges, [100.0, 2.0, 1.0])
    np.testing.assert_array_equal(share, [0.5, 0.25, 0.0])


def test_same_angle_different_apparent_tube_sizes():
    angle = np.arccos(1.0 / 1.344) + np.deg2rad(2.0)
    ray = np.array([np.sin(angle), 0.0, np.cos(angle)])
    xyz = np.array([ray * 60, ray * 180])
    assert forward_fraction(xyz, np.array([1.0, 2.0]), np.ones(2)) == pytest.approx(1.0 / 3.0)


def test_undefined_for_zero_weight():
    xyz = np.array([[0, 0, 100]])
    assert forward_fraction(xyz, np.array([2.0]), np.zeros(1)) is None
    assert forward_fraction(xyz[:0], np.zeros(0), np.zeros(0)) is None
