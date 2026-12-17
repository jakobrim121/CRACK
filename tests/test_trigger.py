"""A known trigger can separate a weak prompt ring from a much brighter flash."""

import numpy as np
import pytest

from wcte_duet import fit_hits
from wcte_duet.api import _configure


@pytest.mark.parametrize("window", [(1, 1), (0, np.inf), (20, -10), (0, 2, 3)])
def test_invalid_trigger_interval(window):
    with pytest.raises(ValueError, match="prompt_search_ns"):
        fit_hits([], [], [], incoming_particle="pion", prompt_search_ns=window)


def test_trigger_incompatible_with_fixed_window():
    with pytest.raises(ValueError, match="prompt_search_ns"):
        fit_hits(
            [],
            [],
            [],
            incoming_particle="proton",
            prompt_search_ns=(0, 30),
            prompt_window_ns=(0, 15),
        )


@pytest.mark.parametrize("offset", [-800.0, 0.0, 635.0])
def test_trigger_moves_with_clock_and_preserves_delayed_light(offset):
    _configure("simulation")
    from wcte_duet._solver.stages.connected_readouts import select_gate

    t = offset + np.r_[np.repeat(8.0, 5), 14.0, np.repeat(200.0, 25)]
    ids = np.arange(len(t))
    gate, data, indices, enabled, changed = select_gate(
        ids, np.ones_like(t), t, "pion", "wcsim", None, (offset + 5, offset + 12)
    )
    assert enabled and not changed
    np.testing.assert_allclose(gate, [offset, offset + 15])
    np.testing.assert_array_equal(indices, np.arange(6))
    assert data["late"]["sites"] == 25


def test_empty_trigger_interval_does_not_return_late_hits():
    result = fit_hits(
        [0, 1, 2],
        [2.0, 1.0, 3.0],
        [80.0, 81.0, 81.0],
        incoming_particle="pion",
        pmt_id_space="wcsim",
        prompt_search_ns=(-5.0, 30.0),
    )
    assert result.info.prompt_search_ns == (-5.0, 30.0)
    assert not result.info.manual_window
    assert not result.has_prompt_hits and result.hadronic.count == 0


def test_known_trigger_preserves_native_peak_when_it_already_agrees():
    _configure("simulation")
    from wcte_duet._solver.stages.connected_readouts import select_gate

    t = np.r_[np.full(40, 11.6), 120.0, 330.0]
    args = (np.arange(len(t)), np.ones_like(t), t, "pion", "wcsim", None)
    base = select_gate(*args)
    candidate = select_gate(*args, (0.0, 35.0))
    assert candidate[0] is base[0] is None
    np.testing.assert_array_equal(candidate[2], base[2])
    assert candidate[3:] == base[3:]


def test_earlier_peak_keeps_the_entire_prompt_gate():
    """The search excludes the last 30 ns before a flash, the fit does not."""
    _configure("simulation")
    from wcte_duet._solver.stages.connected_readouts import anchor

    # The bright pulse at 35 ns restricts the earlier peak search to t < 5.
    # The peak at 0 defines [-8, 7). The pulse at 6 belongs in the fit.
    times = np.r_[np.zeros(60), 6.0, 7.0, np.full(100, 35.0)]
    gate, _, selected = anchor(np.arange(len(times)), np.ones_like(times), times, "wcsim")
    np.testing.assert_allclose(gate, [-8.0, 7.0])
    np.testing.assert_array_equal(selected, np.arange(61))
