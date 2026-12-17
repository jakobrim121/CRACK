"""Properties of the optional in-flight review with a delayed muon."""

from importlib import import_module

import numpy as np
import pytest


@pytest.fixture(scope="module")
def review():

    yield import_module("wcte_duet._solver.vertices.prior_scatter")


def test_single_muon_cannot_exclude_an_independent_group(review):
    q = np.ones(4)
    f = np.eye(4)
    assert not review.shares_muon(q, f, 1, f[:, 2])
    assert review.shares_muon(q, f, 1, f[:, 2:].sum(1))
    assert not review.shares_muon(q, f, 1, None)
    assert not review.shares_muon(q, f, 0, np.ones(4))


def test_reciprocal_coverage_counts_each_pulse_once(review):
    # Two apparent groups each encompass the same muon light. That single
    # portion is insufficient to account for their *combined* charge.
    f = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])
    assert not review.shares_muon(np.ones(2), f, 1, np.array([0.0, 0.4]))
    assert not review.shares_muon(np.ones(2), f, 1, np.array([0.8, 0.8]))
    assert review.shares_muon(np.ones(2), f, 1, np.array([0.0, 0.8]))


def test_evidence_must_agree(review):
    assert review.redundant((-4.0, -1.0))
    for pair in [
        None,
        (-np.inf, -1.0),
        (np.nan, -1.0),
        (-4.0, 0.0),
        (-np.log(19.0), -1.0),
        (1.0, -1.0),
    ]:
        assert not review.redundant(pair)


def test_earlier_energy_transfer_is_local(review):
    model = review.Path("pion", 90.0)
    from wcte_duet._solver.decay.decay_chain import law

    decay = law(model, 6, "decay", 0.3)
    zero = review.upstream_path(model, decay, 2, 0.0)
    loss = review.upstream_path(model, decay, 2, 15.0)
    edges = model.ds * (np.arange(model.k) + 0.5) < model.knots[2]
    np.testing.assert_allclose(zero["opening"], decay["opening"], atol=1e-10)
    np.testing.assert_array_equal(loss["opening"][~edges], decay["opening"][~edges])
    assert np.all(loss["opening"][edges] > decay["opening"][edges])
    np.testing.assert_allclose(loss["power"][3:], decay["power"][3:])
