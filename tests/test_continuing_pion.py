"""A supported elastic turn can precede the normal end of the visible track."""

import pytest

from wcte_duet._solver.tracks.motion_choices import full_range_elastic
from wcte_duet.settings import ring_selection
from wcte_duet.vertex import first_position


@pytest.fixture
def evidence():
    # All models see the same calibrated pulses. Only score differences matter.
    elastic = dict(score=10, complete=True, L=18, effective=70, primary=45, outgoing=60, amp=1.0)
    alternatives = {
        name: dict(elastic, score=score)
        for name, score in (("smooth", 0), ("decay", 3), ("loss", 7))
    }
    models = dict(alternatives, elastic=elastic)
    paths = dict(models=models, distance=18, ambient=-5, base=2, cut=1)
    bend = dict(
        depth=18,
        wall=180,
        opening=37,
        angle=5,
        penalized=6,
        held=2,
        held_score=3,
        bright=2,
        dark=2,
        support=[40, 80],
        pull=0,
        net=8,
        light=130,
        observed=180,
    )
    turn = dict(vertex_cm=[2, -42, -117], angle_deg=5)
    geometry = dict(first_turn_retained=True, turns=[turn])
    return dict(
        continuation_trial=(paths, None),
        natural_trial=(bend, None),
        base=dict(baseline=dict(geometry_q=geometry)),
    )


def test_full_length_track_is_eligible(evidence):
    turn = full_range_elastic(evidence)
    assert turn is evidence["base"]["baseline"]["geometry_q"]["turns"][0]
    point = first_position({}, elastic_turn=turn)
    assert point.source == "geometry" and point.angle_deg == 5
    # A measured estimate already retained by the central fit has priority.
    old = dict(candidate=dict(source="endpoint", vertex_cm=[1, -41, -109]))
    assert first_position(old, elastic_turn=turn).source == "endpoint"
    with ring_selection(50, None):
        assert full_range_elastic(evidence) is None


@pytest.mark.parametrize("missing", ["natural_trial", "continuation_trial"])
def test_both_fits_required(evidence, missing):
    evidence[missing] = None
    assert full_range_elastic(evidence) is None


@pytest.mark.parametrize(
    "field,value",
    [("amp", 0.8), ("complete", False), ("L", 30), ("outgoing", 10), ("primary", 14)],
)
def test_reject_clipped_unmatched_or_weak_tracks(evidence, field, value):
    evidence["continuation_trial"][0]["models"]["elastic"][field] = value
    assert full_range_elastic(evidence) is None


@pytest.mark.parametrize("model", ["decay", "smooth", "loss"])
def test_competing_explanation(evidence, model):
    evidence["continuation_trial"][0]["models"][model]["score"] = 11 if model == "loss" else 9
    assert full_range_elastic(evidence) is None


def test_small_margin_over_decay_does_not_substitute_for_missing_light(evidence):
    # A score advantage of four passes ln(19) but falls short of 2 ln(19).
    evidence["continuation_trial"][0]["models"]["decay"]["score"] = 6
    assert full_range_elastic(evidence) is None


def test_missing_decay_comparison_is_not_evidence(evidence):
    del evidence["continuation_trial"][0]["models"]["decay"]
    assert full_range_elastic(evidence) is None


@pytest.mark.parametrize("alternative", ["base", "cut"])
def test_competing_uninterrupted_or_shortened_track(evidence, alternative):
    evidence["continuation_trial"][0][alternative] = 9
    assert full_range_elastic(evidence) is None


@pytest.mark.parametrize("field", ["held", "held_score", "bright", "dark", "penalized"])
def test_bend_must_survive_detector_cross_checks(evidence, field):
    evidence["natural_trial"][0][field] = 0
    assert full_range_elastic(evidence) is None


def test_removed_turn_cannot_supply_the_position(evidence):
    evidence["base"]["baseline"]["geometry_q"]["first_turn_retained"] = False
    assert full_range_elastic(evidence) is None
