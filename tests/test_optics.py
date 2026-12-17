"""Analytic fixtures isolate optical decisions from the slow trajectory search."""

from itertools import combinations

import numpy as np
import pytest

from wcte_duet import Partition, review_optics
from wcte_duet.continuity import GROUP_INDEX, LIGHT_SPEED_CM_NS
from wcte_duet.resolution import PairReview, image_groups


def cone():
    """A tilted 34 degree cone with ten missing receivers on two modules."""
    azimuth = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    angle = np.deg2rad(34)
    tilt = np.deg2rad(17)
    rays = np.column_stack(
        [
            np.sin(angle) * np.cos(azimuth),
            np.sin(angle) * np.sin(azimuth),
            np.full(60, np.cos(angle)),
        ]
    )
    rotation = np.array(
        [[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]]
    )
    radius = np.linspace(130, 240, 60)
    positions = radius[:, None] * (rays @ rotation.T)
    times = 2300 + radius * GROUP_INDEX / LIGHT_SPEED_CM_NS
    prior = np.tile([0.05, 0.85, 0.10], (60, 1))
    removed = prior.copy()
    removed[:10] = [0.90, 0.00, 0.10]
    return dict(
        ids=100 * (np.arange(60) // 5) + np.arange(60) % 5,
        charges_pe=np.linspace(0.8, 3, 60),
        times_ns=times,
        positions_cm=positions,
        early=Partition(prior, 1),
        original=Partition(removed, 1),
        hadronic=Partition(removed.copy(), 1),
    )


def test_arc_recovery_uses_only_the_local_background_budget():
    event = cone()
    prior = event["early"].fractions
    original = event["original"].fractions.copy()
    result = review_optics(**event)
    assert result.arc.applied
    assert result.arc.core_opening_deg == pytest.approx(34)
    assert result.arc.combined_opening_deg == pytest.approx(34)
    np.testing.assert_allclose(result.mixed.fractions, prior)
    np.testing.assert_array_equal(event["original"].fractions, original)
    np.testing.assert_array_equal(event["hadronic"].fractions, original)
    np.testing.assert_array_equal(result.mixed.fractions[:, 2], original[:, 2])
    np.testing.assert_allclose(result.mixed.fractions.sum(1), 1)
    assert result.mixed.count == result.resolved.count == 2


def test_no_borrowing_from_a_competing_ring():
    event = cone()
    event["original"].fractions[:10] = [0.66, 0, 0.34]
    result = review_optics(**event)
    assert result.arc.applied
    np.testing.assert_allclose(result.arc.restored[:10], 0.61)
    np.testing.assert_allclose(result.mixed.fractions[:10, 2], 0.34)


def test_isolated_late_hit_is_excluded_from_supported_arc():
    event = cone()
    event["times_ns"][0] += 8
    result = review_optics(**event)
    assert result.arc.applied
    assert result.arc.restored[0] == 0
    assert np.count_nonzero(result.arc.restored) == 9


@pytest.mark.parametrize("failure", ["delay", "axis", "one module", "no tag", "line", "shift"])
def test_conservative_arc_vetoes(failure):
    event = cone()
    if failure == "delay":
        event["times_ns"][:10] += 6
    elif failure == "axis":
        event["positions_cm"][:10, 2] *= -1
    elif failure == "one module":
        event["ids"][:10] = np.arange(10)
    elif failure == "no tag":
        event["early"] = Partition(event["early"].fractions, 0)
    elif failure == "line":
        event["positions_cm"][:] = [10, 10, 50]
    else:
        event["bypass"] = "shifted prompt"
    result = review_optics(**event)
    assert not result.arc.applied
    assert result.mixed is event["original"]
    assert not result.arc.restored.any()


def shower():
    """Two indistinguishable arms before the incident column in matrix order."""
    points = 80
    light = np.zeros((points, 4))
    light[:40] = [0.20, 0.42, 0.38, 0.0]
    light[40:] = [0.08, 0.0, 0.0, 0.92]
    beam = light[:, 3]
    pure = Partition(np.column_stack([1 - beam, beam]), 1)
    return dict(
        ids=np.arange(points),
        charges_pe=np.ones(points),
        times_ns=np.zeros(points),
        positions_cm=np.ones((points, 3)),
        early=Partition(light.copy(), 3),
        original=Partition(light, 3),
        hadronic=pure,
        joint_shower=True,
    )


def test_conversion_keeps_particle_hypothesis_and_combines_unresolved_image():
    inputs = shower()
    result = review_optics(**inputs)
    assert result.sources == ((1, 2), (3,))
    assert result.mixed.count == 3 and result.resolved.count == 2
    assert result.pairs[0].overlap == pytest.approx(1)
    assert result.pairs[0].contrast_bits == pytest.approx(0, abs=1e-12)
    assert result.resolved.beam_column == 2
    np.testing.assert_allclose(result.resolved.fractions[:40, 1], 0.8)
    np.testing.assert_array_equal(result.mixed.fractions[:, 3], result.resolved.fractions[:, 2])
    np.testing.assert_allclose(result.resolved.fractions.sum(axis=1), 1)


@pytest.mark.parametrize(
    "evidence", ["incoming", "hadron", "majority", "separate", "shape", "time"]
)
def test_overlap_alone_cannot_remove_a_particle(evidence):
    inputs = shower()
    light = inputs["original"].fractions
    if evidence == "incoming":
        inputs["original"] = Partition(light, 1)
    elif evidence == "hadron":
        inputs["hadronic"] = Partition(light.copy(), 3)
    elif evidence == "majority":
        light[0] = [0.1, 0.53, 0.37, 0]
    elif evidence == "separate":
        inputs["joint_shower"] = False
    elif evidence == "shape":
        light[:20] = [0.3, 0.49, 0.21, 0]
        light[20:40] = [0.3, 0.21, 0.49, 0]
    else:
        light[:20] = [0.2, 0.438, 0.362, 0]
        light[20:40] = [0.2, 0.362, 0.438, 0]
        inputs["times_ns"][:20] = 12
    result = review_optics(**inputs)
    assert not result.pairs[0].unresolved
    if evidence == "time":
        assert result.pairs[0].reason == "timing separation"
    assert result.resolved is result.mixed


def test_complete_linkage_prevents_chain_collapse():
    edges = tuple(
        PairReview(i, j, 1, 0, 0, 0, 0, "indistinguishable") for i, j in combinations([1, 2, 3], 2)
    )
    assert image_groups(3, edges) == ((1, 2, 3),)
    assert image_groups(3, (edges[0], edges[2])) == ((1, 2), (3,))


def test_permutation_of_prompt_rows_is_reversible():
    inputs = cone()
    reference = review_optics(**inputs)
    order = np.random.default_rng(734).permutation(len(inputs["ids"]))
    for key, value in inputs.items():
        if isinstance(value, Partition):
            inputs[key] = Partition(value.fractions[order], value.beam_column)
        else:
            inputs[key] = value[order]
    result = review_optics(**inputs)
    np.testing.assert_array_equal(result.mixed.fractions, reference.mixed.fractions[order])
