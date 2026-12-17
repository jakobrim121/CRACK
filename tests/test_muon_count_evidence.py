"""Check physically joined muon groups and independent additional light."""

import unittest
from types import SimpleNamespace

import numpy as np

from wcte_duet._solver.optics.counting import TrackCounting, use_track_counting
from wcte_duet.api import _configure


class MuonCountEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _configure("simulation")

    def test_three_groups_follow_resolved_turns_on_one_muon(self):
        from wcte_duet._solver.optics.reviews.muon_count_evidence import has_resolved_track_turn

        def direction(angle):
            angle = np.deg2rad(angle)
            return np.array([np.sin(angle), 0.0, np.cos(angle)])

        starts = [
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.25),
            np.array([0.0, 0.0, 0.25]) + 0.25 * direction(8.0),
        ]
        candidate = {
            "_wall_direct_geometry": {
                column: ("muon", np.r_[start, direction(angle), np.zeros(3), 0.5, 0.5, -3.0])
                for column, start, angle in zip((1, 3, 5), starts, (0.0, 8.0, 16.0), strict=True)
            },
            "_template": SimpleNamespace(core_groups=((1,), (3,), (5,))),
        }
        with use_track_counting(TrackCounting(15.0, 7.0)):
            self.assertTrue(has_resolved_track_turn(candidate))
        with use_track_counting(TrackCounting(15.0, 9.0)):
            self.assertFalse(has_resolved_track_turn(candidate))

    def test_each_additional_ring_needs_new_pmt_support(self):
        from wcte_duet._solver.optics.reviews.muon_count_evidence import independent_light

        choice = SimpleNamespace(
            model=SimpleNamespace(q=np.ones(50)),
            event=SimpleNamespace(pmt_ids=np.arange(50)),
            minimum=15.0,
        )
        initial = np.ones((50, 2))
        initial[:20, 0] = 0.0
        initial[:, 1] = 1.0 - initial[:, 0]
        fitted = np.zeros((50, 4))
        fitted[:20, 1] = 1.0
        fitted[20:35, 2] = 1.0
        fitted[35:, 3] = 1.0
        primary = {"fractions": {"prompt": initial}}
        challenger = {"fractions": {"prompt": fitted}}
        self.assertTrue(independent_light(choice, primary, challenger))
        fitted[-1, :] = [1.0, 0.0, 0.0, 0.0]
        self.assertFalse(independent_light(choice, primary, challenger))
