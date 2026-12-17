"""Conservation and geometry checks with synthetic pulse fractions only."""

from importlib import import_module

import numpy as np
import pytest


@pytest.fixture(scope="module")
def optics():
    yield {
        k: import_module("wcte_duet._solver.sharing." + k)
        for k in ("electron_arc", "incident_exchange", "optical_exchange", "optical_support")
    }


@pytest.mark.parametrize("number", [1, 2, 6])
def test_multiple_groups_share_one_background_budget(optics, number):
    rng = np.random.default_rng(123)
    f = rng.dirichlet(np.ones(number + 2), 400)
    q = rng.uniform(0.02, 8.0, len(f))
    columns = list(range(2, 2 + number))
    p = rng.uniform(0.0, 1.0, (len(f), number))
    p[:5] = 1.0
    flux = rng.uniform(0.0, 3.0, p.shape)
    out = optics["optical_exchange"].exchange(f, q, columns, p, flux)
    np.testing.assert_array_equal(f[:, 1], out[:, 1])
    np.testing.assert_allclose(q @ out, q @ f, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(out.sum(1), 1.0, rtol=0.0, atol=1e-12)
    assert out.min() > -1e-12
    assert not np.array_equal(out, f)


def test_exchange_cannot_move_beam_charge_without_opposite_flow(optics):
    fn = optics["incident_exchange"].balance
    q = np.array([3.0, 6.0, 4.0, 3.0])
    b = np.array([0.9, 0.8, 0.4, 0.1])
    field = np.array(
        [[0.3, 0.01, 0.4, 0.2], [0.4, 0.02, 0.1, 0.1], [4.0, 4.0, 0.1, 0.1], [1.0, 0.9, 0.1, 0.4]]
    )
    assert fn(q, b, np.zeros(4), field, 1.0) is None
    delta = fn(q, b, 1.0 - b, field, 1.0)
    assert delta[0] < 0.0 and delta[-1] > 0.0
    assert abs(delta @ q) < 1.0e-12
    assert ((b + delta >= 0.0) & (b + delta <= 1.0)).all()


@pytest.mark.parametrize("threshold", [0.25, 30.25])
def test_trajectory_derivatives(optics, threshold):
    arc = optics["electron_arc"].Arc(
        np.array([0.0, 0.0, 1.0]), 50.0, 15.0, 10.0, threshold=threshold
    )
    x = np.random.default_rng(98).normal(size=arc.n) * 0.1
    J = arc.optical(x)[0]
    for j, step in enumerate(np.eye(len(x)) * 1.0e-6):
        arc.optical(x + step)
        upper = arc.rays.copy()
        arc.optical(x - step)
        observed = (upper[:, :7] - arc.rays[:, :7]) / 2.0e-6
        np.testing.assert_allclose(observed, J[:, :, j], rtol=0.0, atol=1e-7)


def test_detector_support_is_per_module_and_preserves_unmatched_light(optics):
    propose = optics["optical_support"].expanded
    q = np.ones(80)
    ids = np.arange(80) // 10 * 100 + np.arange(80) % 10
    H = np.zeros((80, 3))
    H[:, 0] = 0.1
    H[:40, 1] = 0.9
    H[40:, 2] = 0.9
    M = np.tile([0.05, 0.95], (80, 1))
    R, b = propose(H, 1, M, 1, ids, q)
    assert b == 1 and R.shape == H.shape
    np.testing.assert_allclose(R.sum(1), 1.0)
    np.testing.assert_allclose(R[:, 0], M[:, 0])
    # An apparent extra ring carried by just one module is insufficient.
    H[50:, 0] = 1.0
    H[50:, 2] = 0.0
    assert propose(H, 1, M, 1, ids, q) is None
    assert propose(H, 1, M, 0, ids, q) is None


def test_keep_unrelated_optical_group(optics):
    q = np.ones(160)
    ids = np.arange(len(q)) // 10 * 100 + np.arange(len(q)) % 10
    H = np.eye(4)[np.repeat([1, 2, 3, 0], 40)]
    M = np.eye(3)[np.repeat([1, 1, 1, 2], 40)]
    assert optics["optical_support"].expanded(H, 1, M, 1, ids, q) is None


def test_exchange_prefers_two_clear_assignments(optics):
    # A PMT with no assigned background can only donate. The other
    # two can only receive. Equal charge per tube makes the expected
    # ratio of the transfers transparent.
    f = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    p = np.array([[0.0], [0.25], [0.75]])
    q = np.ones(3)
    flux = np.ones_like(p)
    out = optics["optical_exchange"].exchange(f, q, [2], p, flux)
    np.testing.assert_allclose(out[:, 2], [0.375, 0.0625, 0.5625])
    np.testing.assert_allclose(q @ out, q @ f)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)


def test_extended_image_uses_fractional_support_outside_one_module(optics):
    extended = optics["optical_support"].extended_image
    ids = np.concatenate([100 * index + np.arange(16) for index in range(3)])
    f = np.ones(len(ids))
    # 16 + 16 + 14 leaves exactly 30 after omitting either full module.
    f[-4:] = 0.5
    assert extended(ids, f)
    assert extended(ids[::-1], f[::-1])
    f[-1] -= 0.01
    assert not extended(ids, f)
    assert not extended(ids[:16], np.ones(16))
