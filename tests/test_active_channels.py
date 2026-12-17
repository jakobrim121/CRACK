"""Changing which channels are live must not move any part of the detector."""

import numpy as np
import pytest

from wcte_duet import fit_hits, load_active_pmts
from wcte_duet._solver import detector_profile as profile


@pytest.mark.parametrize("bad", [None, [], [1.5], [[3]], [3, 3], [-1], [99], [20000]])
def test_bad_channel_list_fails_before_geometry_is_loaded(bad):
    with pytest.raises(ValueError):
        fit_hits([], [], [], detector="wcte", active_pmt_ids=bad, incoming_particle="proton")


def test_reject_simulation_with_measured_mask():
    with pytest.raises(ValueError, match="mask|active_pmt_ids"):
        fit_hits([], [], [], detector="simulation", active_pmt_ids=[1], incoming_particle="pion")


def test_load_text_and_numpy(tmp_path):
    ids = np.arange(18, -1, -1)
    np.save(tmp_path / "ids.npy", ids)
    np.savetxt(tmp_path / "ids.txt", ids, fmt="%d")
    for file in tmp_path.iterdir():
        np.testing.assert_array_equal(load_active_pmts(file), np.sort(ids))


def test_masks_in_one_root_file(tmp_path):
    uproot = pytest.importorskip("uproot")
    source = tmp_path / "production.root"
    with uproot.recreate(source) as f:
        f["Configuration"] = {"good_wcte_pmts": np.array([[1, 2, 8], [3, 4, 5]])}
    with pytest.raises(ValueError, match="Multiple"):
        load_active_pmts(source)
    np.testing.assert_array_equal(load_active_pmts(source, entry=1), [3, 4, 5])


@pytest.mark.parametrize("mode", ["all", "no_centre", "irregular"])
def test_optics_follow_active_mask(mode, monkeypatch):
    monkeypatch.setattr(profile, "_active", None)
    monkeypatch.setattr(profile, "_channels", None)
    survey = profile._survey()
    live = survey["pmt_ids"]
    if mode == "no_centre":
        live = live[live % 100 != 0]
    if mode == "irregular":
        # Exercise disabled modules, single working tubes and gaps in the mask.
        live = live[(live // 100 % 5 != 0) & ((live % 100 == 2) | (live // 100 % 3 != 0))][::2]
    profile.select("wcte", live[::-1])
    profile.select("wcte", live)
    ids, positions, normals, slots, centres = profile.geometry()
    np.testing.assert_array_equal(ids, live)
    assert len(slots) == len(centres) == 97
    assert positions.shape == normals.shape == (len(ids), 3)
    tubes = profile.tubes()
    np.testing.assert_array_equal(np.sort(100 * tubes[:, 1] + tubes[:, 2] - 1), ids)
    ids, mod, kernel = profile.return_grid()
    modules, indices = np.unique(ids // 100, return_inverse=True)
    np.testing.assert_array_equal(indices, mod)
    assert kernel.shape == (len(ids), len(modules), 41)
    assert np.isfinite(kernel).all() and kernel.min() >= 0.0
    assert (kernel.sum(axis=(1, 2)) > 0.0).all()
    assert not kernel[np.arange(len(ids)), mod].any()
    with pytest.raises(RuntimeError, match="fresh Python"):
        profile.select("wcte", live[:-1])
    with pytest.raises(RuntimeError, match="fresh Python"):
        profile.select("simulation")
    np.testing.assert_array_equal(profile.active_ids(), live)
