"""The example must illuminate the intended tubes after WCSim-to-WCTE mapping."""

from importlib.resources import files

import numpy as np

from examples.make_event import direct_pulses
from wcte_duet._solver.optics.model.detector.wctering.seeding.io import (
    load_mapping,
    prepare_event_arrays,
)


def test_survey_numbers_and_indexed_tube_ids():
    with files("wcte_duet").joinpath("_solver", "tubes_native.tsv").open("rb") as table:
        survey = np.loadtxt(table, usecols=(0, 1, 2), dtype=int)

    # Both the WCSim tube and the sensor within its module are one-based in this table.
    expected = {tube - 1: 100 * slot + sensor - 1 for tube, slot, sensor in survey}
    assert set(expected) == set(range(len(survey)))
    assert expected == load_mapping()


def test_synthetic_input_survives_mapping_and_prompt_selection():
    ids, pe, ns = direct_pulses()
    assert len(np.unique(ids)) == len(ids) > 15
    event = prepare_event_arrays(0, ids, pe, ns)
    mapped = load_mapping()
    np.testing.assert_array_equal(event.input_indices, np.arange(len(ids)))
    np.testing.assert_array_equal(event.pmt_ids, [mapped[p] for p in ids])
    np.testing.assert_array_equal(event.charges_pe, pe)
    np.testing.assert_array_equal(event.times_ns, ns)


def test_tutorial_root_excerpt_and_live_mask():
    """The tutorial must use the complete live survey, including silent receivers."""
    import pytest

    pytest.importorskip("uproot")
    from examples.run2079 import load_example
    from wcte_duet._solver.detector_profile import normalize_ids

    ids, pe, times_ns, live, number = load_example()
    assert number == 15
    assert ids.shape == pe.shape == times_ns.shape == (307,)
    assert np.isfinite(pe).all() and (pe >= 0).all()
    assert (times_ns >= 1972.915).all() and (times_ns < 2372.915).all()
    assert len(normalize_ids(live)) == 1579
    assert len(np.unique(ids)) < len(live)
