"""Event settings, tube counting and saved data, including repeated pulses."""

import json
from itertools import product

import numpy as np
import pytest

from wcte_duet import EventInfo, FitResult, Partition, fit_hits, load_pulses, save_result
from wcte_duet.api import _configure
from wcte_duet.continuity import ArcReview
from wcte_duet.settings import merge_angle, minimum_pmts, ring_selection


@pytest.mark.parametrize(
    "key, value",
    [
        ("min_pmts", 0),
        ("min_pmts", -1),
        ("min_pmts", True),
        ("min_pmts", 1.2),
        ("track_merge_angle_deg", -1),
        ("track_merge_angle_deg", 181),
        ("track_merge_angle_deg", True),
        ("track_merge_angle_deg", float("nan")),
        ("vertex_mode", ""),
        ("event_id", 0.5),
        ("event_id", True),
    ],
)
def test_bad_selections(key, value):
    with pytest.raises(ValueError, match=key):
        fit_hits([], [], [], incoming_particle="pion", **{key: value})


def test_return_to_default_after_exception():
    with ring_selection(np.int64(8), np.float64(3.5)):
        with pytest.raises(ArithmeticError):
            with ring_selection(1, 0):
                assert minimum_pmts() == 1 and merge_angle(7) == 0
                raise ArithmeticError
        assert minimum_pmts() == 8 and merge_angle(7) == 3.5
    assert minimum_pmts() == 15 and merge_angle(7) == 7


def test_support_probabilities_against_all_possible_hits():
    _configure("simulation")
    from wcte_duet._solver.light.supported_coherence import tail
    from wcte_duet._solver.sharing.secondary_budget import occupancy

    probabilities = np.array([[0.0, 0.1, 0.4, 1.0], [0.2, 0.5, 0.3, 0.12]])
    outcomes = np.array(list(product([False, True], repeat=4)))
    masses = np.prod(np.where(outcomes[:, None, :], probabilities, 1.0 - probabilities), axis=2)
    for minimum in range(1, 6):
        with ring_selection(minimum, None):
            expected = masses[outcomes.sum(1) >= minimum].sum(0)
            np.testing.assert_allclose(tail(probabilities), expected, atol=1.0e-13)
            # Three certain pulses, but only two independent tubes.
            n, sd, chance = occupancy(np.array([10, 10, 30]), np.ones(3), np.ones(3))
            assert (n, sd, chance) == (2.0, 0.0, float(minimum <= 2))


def test_unsupported_light_returns_to_background_and_beam_tag_follows():
    ids = np.array([4, 4, 9, 11])
    p = Partition(np.array([[0.2, 0.1, 0.7], [0.6, 0.4, 0.0], [0.8, 0.0, 0.2], [1.0, 0.0, 0.0]]), 2)
    np.testing.assert_array_equal(p.pmt_counts(ids), [3, 1, 2])
    assert p.supported(ids, 1) is p
    kept = p.supported(ids, 2)
    assert kept.beam_column == 1 and kept.count == 1
    np.testing.assert_allclose(kept.fractions[:, 0], [0.3, 1.0, 0.8, 1.0])
    np.testing.assert_allclose(kept.fractions[:, 1], p.fractions[:, 2])
    empty = p.supported(ids, 3)
    assert empty.count == empty.beam_column == 0
    np.testing.assert_array_equal(empty.fractions, np.ones((4, 1)))


def test_hit_lists_and_archive(tmp_path):
    part = Partition(np.array([[0.0, 0.4, 0.6], [0.8, 0.2, 0.0], [0.1, 0.5, 0.4]]), 1)
    result = FitResult(
        input_indices=np.array([4, 1, 0]),
        pmt_ids=np.array([10, 10, 18]),
        charges_pe=np.array([5.0, 10.0, 5.0]),
        times_ns=np.array([3.0, 4.0, 5.0]),
        hadronic=part,
        original_mixed=part,
        mixed=part,
        resolved=part,
        sources=((1,), (2,)),
        arc=ArcReview("unchanged", np.zeros(3)),
        pairs=(),
        in_flight=False,
        in_flight_strict=False,
        shifted_prompt=False,
        min_pmts=2,
        track_merge_angle_deg=0.0,
        info=EventInfo(17, "pion", "simulation", "wcsim", (0.0, 10.0), False, 5, 5, 1, 0, 4),
        decay_path_cm=7.0,
        decay_muon_fraction=np.array([0.6, 0.0, 0.4]),
    )
    assert result.has_ring_support and result.prompt_pmts == 2
    np.testing.assert_array_equal(result.hits(0).charges_pe, [8.0, 0.5])
    track = result.hits(2, view="mixed")
    np.testing.assert_array_equal(track.input_indices, [4, 0])
    np.testing.assert_array_equal(track.pmt_ids, [10, 18])
    np.testing.assert_array_equal(track.times_ns, [3.0, 5.0])
    np.testing.assert_array_equal(track.charges_pe, [3.0, 2.0])
    for invalid in (True, 1.5, 3, -1):
        with pytest.raises(IndexError):
            result.hits(invalid)
    with pytest.raises(ValueError):
        result.hits(1, view="anything")
    path = tmp_path / "event.npz"
    save_result(path, result)
    with pytest.raises(FileExistsError):
        save_result(path, result)
    with np.load(path, allow_pickle=False) as packed:
        meta = json.loads(packed["metadata"].item())
        assert meta["event"]["event_id"] == 17 and meta["min_pmts"] == 2
        assert meta["mixed"]["pmt_counts"] == [2, 2, 2]
        assert meta["first_interaction_cm"] is None
        np.testing.assert_array_equal(packed["decay_muon_fraction"], result.decay_muon_fraction)
    raw = tmp_path / "raw.npz"
    np.savez(raw, raw_pmt_ids=result.pmt_ids, charges=result.charges_pe, times=result.times_ns)
    for new, old in zip(load_pulses(path), load_pulses(raw), strict=True):
        np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize("n", [0, 1, 7])
def test_sparse_event_cli(n, monkeypatch, tmp_path, capsys):
    """Do not let an interaction flag masquerade as a measured ring."""
    from wcte_duet.__main__ import main

    data = tmp_path / "sparse.npz"
    output = tmp_path / "fit.npz"
    np.savez(data, raw_pmt_ids=np.arange(1, n + 1), charges=np.ones(n), times=np.full(n, 10.0))
    monkeypatch.setattr(
        "sys.argv",
        [
            "wcte_duet",
            "fit",
            str(data),
            str(output),
            "--particle",
            "pion",
            "--ids",
            "wcsim",
            "--detector",
            "simulation",
            "--min-pmts",
            "12",
            "--event-id",
            "18",
            "--vertex-mode",
            "basic",
        ],
    )
    main()
    with np.load(output, allow_pickle=False) as saved:
        header = json.loads(str(saved["metadata"]))
        assert header["min_pmts"] == 12 and header["event"]["event_id"] == 18
        assert header["vertex_mode"] == "basic" and not header["has_ring_support"]
        assert header["prompt_pmts"] == n and header["has_prompt_hits"] == bool(n)
        for view in ("mixed", "hadronic", "resolved"):
            assert header[view]["count"] == 0
            np.testing.assert_array_equal(saved[view], np.ones((n, 1)))
    assert "distinct prompt PMTs" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        main()
