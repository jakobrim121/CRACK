"""Optical charge, electron transport and distinct-PMT support checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wcte_duet.api import _configure


class AnalyticReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _configure("simulation")

    def test_electron_turns_cannot_borrow_a_companion_tracks_charge(self):
        from wcte_duet._solver.optics.reviews.observable_electron_turns import partition

        hits = 80
        photons = np.ones(hits, dtype=int)
        choice = SimpleNamespace(model=SimpleNamespace(q=photons), minimum=15.0)
        pooled = np.full(hits, 0.8)
        row = dict(
            label="mixed_track",
            count=1,
            _template=SimpleNamespace(core_groups=((1, 3),)),
            _rates=np.empty((hits, 5)),
            _electron_paths=[((3,), np.zeros(12))],
            fractions={"prompt": np.column_stack([1.0 - pooled, pooled])},
            neighborhoods=[dict(gate_pmt_support=64.0)],
        )
        with (
            patch(
                "wcte_duet._solver.optics.reviews.photon_partition.photon_numbers",
                return_value=photons,
            ),
            patch(
                "wcte_duet._solver.optics.reviews.observable_electron_turns.electron_share",
                return_value=np.full(hits, 0.1),
            ) as measure,
            patch(
                "wcte_duet._solver.optics.reviews.observable_electron_turns.estimate"
            ) as estimate,
        ):
            self.assertIs(partition(choice, row), row)
            self.assertEqual(measure.call_args.args[2], (3,))
            estimate.assert_not_called()

        intervals = np.zeros((hits, 2))
        intervals[40:60, 0] = pooled[40:60]
        intervals[60:, 1] = pooled[60:]
        with (
            patch(
                "wcte_duet._solver.optics.reviews.photon_partition.photon_numbers",
                return_value=photons,
            ),
            patch(
                "wcte_duet._solver.optics.reviews.observable_electron_turns.electron_share",
                return_value=intervals.sum(1),
            ),
            patch(
                "wcte_duet._solver.optics.reviews.observable_electron_turns.estimate",
                return_value=(intervals, np.array([16.0, 16.0]), [0.0, 0.0, 1.0]),
            ),
        ):
            fitted = partition(choice, row)
            self.assertEqual(fitted["count"], 2)
            np.testing.assert_array_equal(fitted["fractions"]["prompt"][:40, 1], pooled[:40])
            np.testing.assert_array_equal(fitted["fractions"]["prompt"][:, 1:].sum(1), pooled)

    def test_electron_turns_at_the_water_range_boundary(self):
        from wcte_duet._solver.optics.model.bridge_soft_mesh.material import material
        from wcte_duet._solver.optics.reviews.observable_electron_turns import kinematics

        limit = material("electron")["maximum_range_mm"]
        path = np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                np.nextafter(limit / 1000.0, 0.0),
                0.83,
                np.log(0.045),
            ]
        )
        rounded = path.copy()
        rounded[9] = np.nextafter(limit / 1000.0, np.inf)
        self.assertGreater(1000.0 * rounded[9], limit)
        expected, actual = kinematics("electron", path), kinematics("electron", rounded)
        for before, after in zip(expected, actual, strict=True):
            self.assertTrue(np.isfinite(after).all())
            np.testing.assert_array_equal(after, before)
        rounded[9] *= 1.001
        self.assertIsNone(kinematics("electron", rounded))

    def test_electron_wall_return_keeps_parent_when_columns_move(self):
        from wcte_duet._solver.optics.reviews.indirect_light import extend
        from wcte_duet._solver.optics.reviews.light_competition import Template
        from wcte_duet._solver.optics.reviews.observable_electron_turns import electron_fields

        path = np.zeros(12)
        field = np.array([[1.0, 2.0, 3.0], [1.0, 4.0, 5.0]])
        arrivals = np.zeros((2, 2))
        template = Template(
            "scene",
            field.T / field.sum(0)[:, None],
            arrivals,
            field.sum(0),
            ((1, 2),),
            np.zeros(2, dtype=int),
            2,
            {},
            np.arange(3),
        )
        choice = SimpleNamespace(minimum=15.0)
        for source, expected in (((1, 2), (1, 2, 3, 4)), ((2,), (2,))):
            row = dict(
                _template=template,
                _rates=field,
                clocks=np.zeros(1),
                label="scene",
                _electron_paths=[(source, path)],
            )
            if len(source) == 1:
                row["_wall_direct_geometry"] = {1: ("pion", path)}
            result = dict(
                neighborhoods=[dict(gate_pmt_support=20.0)],
                fractions={"prompt": np.ones((2, 2)) / 2},
                ring_amplitudes=np.ones(5),
            )
            with (
                self.subTest(source=source),
                patch(
                    "wcte_duet._solver.optics.reviews.indirect_light.survey",
                    return_value=(np.arange(2), None),
                ),
                patch(
                    "wcte_duet._solver.optics.reviews.indirect_light.returned",
                    return_value=(np.ones(2), np.zeros(2), np.zeros(2)),
                ),
                patch(
                    "wcte_duet._solver.optics.reviews.threshold_light.fit_replacement",
                    side_effect=lambda _, t, g: dict(result, _template=t),
                ),
            ):
                updated = extend(choice, row)
                # Component-transfer fits retain the remapped path but can
                # rebuild the light template without a wall-return flag.
                updated.pop("_wall_return_start")
                updated.pop("_wall_direct_geometry")
                self.assertEqual(
                    [columns for _, columns, _ in electron_fields(updated)], [expected]
                )

    def test_ambiguous_one_photon_assignment_is_symmetric(self):
        from wcte_duet._solver.optics.reviews.photon_partition import allocate

        before = np.array([[0.1, 0.45, 0.45], [0.1, 0.8, 0.1], [0.2, 0.4, 0.4]])
        actual = allocate(before, np.array([1, 1, 2]))
        np.testing.assert_allclose(actual, [[0, 0.5, 0.5], [0, 1, 0], [0, 0.5, 0.5]])
        permute = [2, 0, 1]
        np.testing.assert_allclose(
            allocate(before[:, permute], np.array([1, 1, 2])), actual[:, permute]
        )

    def test_repeated_digit_does_not_supply_a_second_tube(self):
        from wcte_duet._solver.optics.counting import TrackCounting, use_track_counting
        from wcte_duet._solver.optics.model.detector.wctering.seeding.analytic_count import eligible

        rows = 18
        fractions = np.array([np.zeros(rows), np.ones(rows)])
        candidate = dict(
            axes=[[0.0, 0.0, 1.0]],
            vertices=[[0.0, 0.0, 0.0]],
            ll=0.0,
            posterior=fractions,
            labels=np.ones(rows, dtype=int),
        )
        ids = np.repeat(np.arange(9), 2)
        with use_track_counting(TrackCounting(15, 7)):
            self.assertFalse(eligible(candidate, 1, np.arange(9), ids, np.ones(rows)))
            self.assertTrue(eligible(candidate, 1, np.arange(rows), np.arange(rows), np.ones(rows)))
