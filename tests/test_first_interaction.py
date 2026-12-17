"""Detector-only tests for the first-interaction review."""

import numpy as np
import pytest

from wcte_duet import Partition


@pytest.fixture(scope="module")
def physics():
    from importlib import import_module

    yield (
        import_module("wcte_duet._solver.sharing.companion"),
        import_module("wcte_duet._solver.sharing.reciprocal_charge"),
    )


@pytest.mark.parametrize("n", (2, 3, 7))
def test_balance(physics, n):
    _, pe = physics
    rng = np.random.default_rng(9472)
    f = rng.dirichlet(np.ones(n) * 0.25, 300)
    f[:5] = np.eye(n)[0]
    q = rng.uniform(0.05, 5.0, len(f))
    before = f.copy()
    adjusted = pe.redistribute(f, q)
    Partition(adjusted, 1)
    assert np.array_equal(f, before)
    np.testing.assert_allclose(q @ adjusted, q @ f, rtol=1e-13)
    np.testing.assert_array_equal(adjusted[q > 4], f[q > 4])
    np.testing.assert_array_equal(adjusted[f == 0], f[f == 0])
    assert np.any(adjusted != f)


def test_no_reverse_partner_or_no_majority(physics):
    _, pe = physics
    f = np.array([[0.7, 0.3], [0.5, 0.5], [0.55, 0.45]])
    np.testing.assert_array_equal(pe.redistribute(f, np.ones(3)), f)


def test_muon_relabel_never_removes_incident(physics):
    test, _ = physics
    f = np.eye(3)[np.repeat([1, 2, 0], 20)]
    q = np.ones(len(f))
    assert test.remove_muon(f, 2, q, f[:, 2]) is None
    assert test.remove_muon(f, 2, q, np.ones(len(q))) is None
    result, tag, j = test.remove_muon(f, 2, q, f[:, 1])
    assert (tag, j) == (1, 1)
    np.testing.assert_array_equal(result[:, tag], f[:, 2])
    np.testing.assert_array_equal(result[:, 0], f[:, 1] + f[:, 0])
    # With active interaction evidence, the decay alone cannot veto it.
    a = test.review(np.arange(len(f)), q, q, "pion", f, 2, f, 2, True, f[:, 1])
    assert a[0] is f and a[2] == "unchanged"


def test_pion_secondary_must_match_a_nonbeam_image(physics):
    test, _ = physics
    y = np.r_[np.ones(20), np.zeros(20)]
    f = np.c_[y, 1 - y]
    m = np.c_[0 * y, 1 - y, y]
    q = np.ones(len(y))
    fit = dict(
        turn=95.0,
        model_occ=20,
        left=0.0,
        ch=80.0,
        diff=8.0,
        root=0.2,
        scale=0.9,
        tail=9.0,
        dt=0.1,
        jitter=0.75,
    )
    assert test.confirmed(fit, np.arange(len(f)), m, 1, q, y)
    assert not test.confirmed(fit, np.arange(len(f)), m, 2, q, y)
    assert not test.confirmed(dict(fit, model_occ=14), np.arange(len(f)), m, 1, q, y)
    assert not test.confirmed(dict(fit, diff=-2.0), np.arange(len(f)), m, 1, q, y)


def test_decay_occupancy_same_depth(physics):
    from wcte_duet._solver.decay import decay_depth as depth

    ids = np.arange(48)
    q = np.ones(len(ids))
    f = np.column_stack([q * 0, q])
    only_pi = np.column_stack([q, 0 * q, q, 0 * q])
    only_mu = only_pi[:, [1, 0, 3, 2]]
    # The average has two visible arms, but neither path has both.
    incompatible = only_pi, np.array([42.0, 42.0]), np.array([only_pi, only_mu])
    pion, pair, weight = depth.allocate(ids, q, f, f, incompatible)
    assert pair is None and weight == 0
    assert pion is not None
    Partition(pion, 1)
    both = only_pi.copy()
    both[24:] = only_mu[24:]
    pion, pair, weight = depth.allocate(ids, q, f, f, (only_pi, np.array([42.0]), both[None]))
    assert weight > 0.99
    Partition(pion, 1)
    Partition(pair, 1)
    np.testing.assert_allclose(pair[:, 2], only_mu[:, 1] * (ids >= 24), atol=1e-12)
    # The full-light parent persists without evidence of a daughter.
    _, pair, weight = depth.allocate(ids, q, None, f, (only_pi, np.array([-18.0]), both[None]))
    assert pair is None and weight < 0.01


def test_module_requires_charge_budget_and_clock():
    from wcte_duet.continuity import GROUP_INDEX, LIGHT_SPEED_CM_NS, recover_module

    phi = np.arange(120) * 2.0 * np.pi / 120
    radius = 180.0
    angle = np.radians(39.0)
    x, y = np.sin(angle) * np.cos(phi), np.sin(angle) * np.sin(phi)
    v = radius * np.column_stack([x, y, np.full(len(x), np.cos(angle))])
    ids = 100 * (np.arange(120) // 10) + np.arange(120) % 10
    mask = ids // 100 == 0
    q = np.ones(len(ids))
    t = q * radius * GROUP_INDEX / LIGHT_SPEED_CM_NS
    f = np.column_stack([mask, ~mask]).astype(float)
    early = np.column_stack([0.15 * mask, 1.0 - 0.15 * mask])
    restored = recover_module(ids, q, t, v, early, 1, f, 1).restored
    assert np.count_nonzero(restored) == 10 and np.max(restored) <= 0.85
    assert recover_module(ids, q, t, v, f, 1, f, 1) is None
    assert recover_module(ids, q, t + 3.0 * mask, v, early, 1, f, 1) is None
    assert recover_module(ids, q, t, v, early, 1, np.c_[f, 0 * q], 1) is None


def test_conversion_keeps_incident_and_requires_visible_displacement(physics):
    from wcte_duet._solver.light.diffuse_conversion import supports_conversion, table

    companion, _ = physics
    assert supports_conversion(20.0, 43.0, 80.0, 50.0)
    assert not supports_conversion(20.0, 43.0, 20.0, 50.0)
    assert not supports_conversion(20.0, 43.0, 80.0, 100.0)
    assert not supports_conversion(40.0, 43.0, 80.0, 50.0)
    assert not supports_conversion(-100.0, 3.0, 80.0, 50.0)
    assert np.all(np.isfinite(table())) and np.min(table()) >= 0.0
    f = np.eye(4)[np.arange(40) % 4]
    balanced, tag = companion.exclude_secondary(f, 2, 1)
    np.testing.assert_array_equal(balanced[:, tag], f[:, 2])
    np.testing.assert_array_equal(balanced[:, 0], f[:, 0] + f[:, 1])
    np.testing.assert_array_equal(balanced[:, 2], f[:, 3])
    with pytest.raises(ValueError):
        companion.exclude_secondary(f, 2, 2)


def test_decay_requires_kinematics_and_independent_delayed_evidence(physics):
    from wcte_duet._solver.selection.delsite_rules import decay_basis

    original = dict(pion_firm=-1, pion_shell=-1)
    broad = dict(pion_visible=-1, pion_clear=-1)
    assert decay_basis({}) is None
    for name in (*original, *broad):
        assert decay_basis({name: -1}) is None
    assert decay_basis(original) == "close"
    assert decay_basis(broad) == "compatible_endpoints"
    assert decay_basis({**original, **broad}) == "close"


@pytest.mark.parametrize("size", (2, 3, 7))
def test_discrete_sharing_conservation(physics, size):
    from wcte_duet._solver.sharing.discrete_balance import balance

    rng = np.random.default_rng(643)
    f = rng.dirichlet(0.05 * np.ones(size), 400)
    q = rng.uniform(0.05, 8.5, len(f))
    initial = f.copy()
    g = balance(f, q)
    Partition(g, 1)
    assert not np.array_equal(g, initial)
    np.testing.assert_array_equal(initial, f)
    np.testing.assert_allclose(q @ g, q @ initial, rtol=1e-12)
    fixed = (q > 5) | ((initial > 1e-5).sum(axis=1) != 2)
    np.testing.assert_array_equal(g[fixed], initial[fixed])
    np.testing.assert_array_equal(g[initial == 0], initial[initial == 0])
    np.testing.assert_allclose(balance(f[::-1], q[::-1])[::-1], g, atol=1e-11)


def test_preserve_support_and_equal_shares(physics):
    from wcte_duet._solver.sharing.discrete_balance import balance

    f = np.tile([0.3, 0.7], (21, 1))
    q = np.ones(len(f))
    np.testing.assert_allclose(balance(f, q), f, atol=1e-12)
    f[:13] = [0.95, 0.05]
    # The highest-probability assignments would leave fewer than 15 tubes.
    assert balance(f, q) is f
