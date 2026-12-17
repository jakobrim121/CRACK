"""A bright module by itself should not decide whether an arc is credible."""

from importlib import import_module

import numpy as np
import pytest


@pytest.fixture(scope="module")
def arc():

    yield import_module("wcte_duet._solver.sharing.secondary_arc")


def ring(arc):
    phi = np.arange(30) * (2.0 * np.pi / 30.0)
    # Perfect cone parallel to the beam, emitted 40 cm from entry.
    rows = np.c_[90.0 * np.cos(phi), 90.0 * np.sin(phi), np.full(30, 160.0)]
    time = np.full(30, (40.0 + 150.0 * arc.SPEED_INDEX) / arc.C_CM_PER_NS)
    labels = np.arange(30)
    ids = 100 * (labels // 6) + labels % 6
    q = np.ones(30)
    q[:6] = 3.0
    return rows, ids, q, time, np.ones(30), 40.0, 0.0


def test_withheld_module(arc):
    data = ring(arc)
    assert arc.coherent(*data)
    data[3][:6] += 7.0
    assert not arc.coherent(*data)


def test_too_few_other_tubes(arc):
    data = ring(arc)
    data[4][20:] = 0.0
    assert not arc.coherent(*data)


def test_near_beam(arc):
    assert arc._near_beam([0.0, 2.0, 20.0])
    assert not arc._near_beam([80.0, 2.0, 20.0])
    assert not arc._near_beam([0.0, 2.0, -15.0])
