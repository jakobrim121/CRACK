"""The extra-light hypothesis may only use charge left over in both views."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wcte_duet.stopped_pion import excess_light, thresholds


def test_thresholds_cover_both_edges():
    np.testing.assert_equal(thresholds(-1.0), thresholds(12.0))
    np.testing.assert_equal(thresholds(310.0), thresholds(276.0))
    assert min(thresholds(85.0)) > 0.0


def test_residual_tests(monkeypatch):
    fake = SimpleNamespace(
        table=lambda: ([0.0], None, None, 0.0), profile=lambda *args: ([0.9], [80.0], [80.0])
    )
    monkeypatch.setitem(sys.modules, "wcte_duet._solver.decay.pion_stop", fake)
    full, capped, support = thresholds(80.0)
    n = int(np.ceil(max(capped, support))) + 40
    ids = np.arange(n) // 19 * 100 + np.arange(n) % 19
    q = np.full(n, 2.0 + 2.0 * full / n)
    none, all_light = np.zeros(n), np.ones(n)
    assert excess_light(ids, q, none, none)
    assert not excess_light(ids, q, none, all_light)
    assert not excess_light(ids, q, all_light, none)
    # A single module cannot establish that the whole residual is too bright.
    bright = np.full(n, 0.25)
    bright[0] += 2.0 * full
    assert not excess_light(ids, bright, none, none)
    fake.profile = lambda *args: ([0.3], [80.0], [80.0])
    assert not excess_light(ids, q, none, none)


@pytest.mark.parametrize("count", (0, 1, 100))
def test_too_little_total_charge(count):
    assert not excess_light(np.arange(count), np.ones(count), np.zeros(count), np.zeros(count))
