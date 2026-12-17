"""Regression tests for the per-event cuts shared by the reconstruction stages."""

import unittest
from math import radians

import numpy as np

from wcte_duet._solver.optics.counting import (
    DEFAULT_TRACK_COUNTING,
    TrackCounting,
    optical_sources_resolved,
    track_counting,
    use_track_counting,
)
from wcte_duet.api import _configure


class RingDefinitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _configure("simulation")

    def test_cut_is_event_local(self):
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with use_track_counting(TrackCounting(3, 3)):
                self.assertEqual(track_counting.get().min_unique_pmts, 3)
                raise RuntimeError("cancelled")
        self.assertEqual(track_counting.get(), DEFAULT_TRACK_COUNTING)

    def test_two_cone_seed_floor_stays_fixed(self):
        from wcte_duet._solver.optics.model.detector.wctering.seeding.search import seed_config

        with use_track_counting(TrackCounting(3.1, 3)):
            config = seed_config()
        self.assertEqual(config.minimum_partition_pmts, 10)
        self.assertEqual(config.minimum_observable_ring_pmts, 4)
        self.assertEqual(config.minimum_three_ring_pmts, 4)

    def test_angular_cut_distinguishes_nearby_and_detached_optical_sources(self):
        axes = [[0, 0, 1], [np.sin(radians(10)), 0, np.cos(radians(10))]]
        same_origin = [[0, 0, 0], [0, 0, 0]]
        separate_origins = [[0, 0, 0], [800, 0, 0]]
        self.assertFalse(optical_sources_resolved(axes, same_origin))
        self.assertTrue(optical_sources_resolved(axes, separate_origins))
        with use_track_counting(TrackCounting(30, 3)):
            self.assertTrue(optical_sources_resolved(axes, same_origin))
