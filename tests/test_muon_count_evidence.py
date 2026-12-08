"""Check physically joined muon groups and independent additional light."""

from types import SimpleNamespace
import unittest

import numpy as np

from wcte import engine
from wcte.counting import TrackCounting, use_track_counting


class MuonCountEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.initialize()

    def test_three_groups_follow_resolved_turns_on_one_muon(self):
        from muon_count_evidence import has_resolved_track_turn

        def direction(angle):
            angle = np.deg2rad(angle)
            return np.array([np.sin(angle), 0., np.cos(angle)])

        starts = [(0., 0., 0.), (0., 0., .25), np.array([0., 0., .25]) + .25 * direction(8.)]
        candidate = {
            "_wall_direct_geometry": {
                column: ("muon", np.r_[start, direction(angle), np.zeros(3), .5, .5, -3.])
                for column, start, angle in zip((1, 3, 5), starts, (0., 8., 16.), strict=True)
            },
            "_template": SimpleNamespace(core_groups=((1,), (3,), (5,))),
        }
        with use_track_counting(TrackCounting(15., 7.)):
            self.assertTrue(has_resolved_track_turn(candidate))
        with use_track_counting(TrackCounting(15., 9.)):
            self.assertFalse(has_resolved_track_turn(candidate))

    def test_each_additional_ring_needs_new_pmt_support(self):
        from muon_count_evidence import independent_light

        choice = SimpleNamespace(
            model=SimpleNamespace(q=np.ones(50)),
            event=SimpleNamespace(pmt_ids=np.arange(50)),
            minimum=15.,
        )
        initial = np.ones((50, 2))
        initial[:20, 0] = 0.
        initial[:, 1] = 1. - initial[:, 0]
        fitted = np.zeros((50, 4))
        fitted[:20, 1] = 1.
        fitted[20:35, 2] = 1.
        fitted[35:, 3] = 1.
        primary = {"fractions": {"prompt": initial}}
        challenger = {"fractions": {"prompt": fitted}}
        self.assertTrue(independent_light(choice, primary, challenger))
        fitted[-1, :] = [1., 0., 0., 0.]
        self.assertFalse(independent_light(choice, primary, challenger))
