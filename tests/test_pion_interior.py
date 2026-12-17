"""An interior candidate must be in time, span modules and have an independent reference ring."""

import json

import numpy as np
import pytest

from wcte_duet import FitResult, Partition, save_result
from wcte_duet.api import _configure
from wcte_duet.continuity import ArcReview
from wcte_duet.settings import ring_selection


@pytest.fixture
def sample(monkeypatch):
    _configure("simulation")
    from wcte_duet._solver.decay import pion_interior as model

    def profile(*args):
        return [0.78], [80.0], [85.0]

    monkeypatch.setattr(model, "profile", profile)
    radius = np.r_[np.full(20, 55.0), np.full(100, 165.0)]
    xyz = np.column_stack([radius, np.zeros(len(radius)), np.full(len(radius), 285.0)])
    _, time = model._projection(xyz, 95.0, model.optics("pion"))
    ids = np.r_[np.arange(20) * 100, np.arange(100) + 3000]
    q = np.ones(len(ids))
    f = (radius > 100.0).astype(float)
    return model.recover, [ids, xyz, q, time, f, q.copy(), q.copy(), np.zeros_like(q), 95.0]


def test_recovery_needs_support_and_protects_muon(sample):
    recover, x = sample
    x[5][0] = 0.0
    x[6][1] = 0.0
    x[7][2] = 0.9
    x[3][3] += 8.0
    a, b = recover(*x)
    assert np.all(a[:4] == 0.0) and np.all(a[4:20] > 0.5)
    assert np.all(b[:3] > 0.5) and b[3] == 0.0
    assert np.all((a >= 0) & (b >= 0) & (x[4] + a + b <= 1.0))
    assert not (a[20:].any() or b[20:].any())
    x[3] += 500.0
    after = recover(*x)
    np.testing.assert_allclose(after, (a, b), atol=1e-10)
    with ring_selection(21, None):
        assert recover(*x) is None


@pytest.mark.parametrize(
    "case", ["late", "duplicates", "few_modules", "weak", "short", "no_reference"]
)
def test_skip_unsafe_cases(sample, case):
    recover, x = sample
    if case == "late":
        x[3][:20] += 8.0
    elif case == "duplicates":
        x[0][0] = x[0][1]
    elif case == "few_modules":
        x[0][:20] = np.r_[np.arange(10), 100 + np.arange(10)]
    elif case == "weak":
        x[5][:] = 0.2
    elif case == "short":
        x[8] = 1.0
    else:
        x[4][:] = 0.0
    assert recover(*x) is None


def test_inclusive_hits_conserve_pe_and_are_replayable(tmp_path, sample):
    recover, x = sample
    x[5][:10] = 0.0
    restored, extra = recover(*x)
    f = x[4] + restored
    h = Partition(np.column_stack((1 - f, f)), 1)
    fit = FitResult(
        np.arange(len(f)),
        x[0],
        x[2],
        x[3],
        h,
        h,
        h,
        h,
        ((1,),),
        ArcReview("test", np.zeros(len(f))),
        (),
        False,
        False,
        False,
        before_interior=x[4],
        pion_extra=extra,
    )
    unmodified = fit.hadronic.fractions.copy()
    initial = fit.hits(1, view="inclusive")
    background = fit.hits(0, view="inclusive")
    assert initial.charges_pe.sum() > fit.incoming_charge_pe
    assert initial.charges_pe.sum() + background.charges_pe.sum() == pytest.approx(x[2].sum())
    np.testing.assert_array_equal(unmodified, fit.hadronic.fractions)
    path = tmp_path / "test.npz"
    save_result(path, fit)
    with np.load(path, allow_pickle=False) as result:
        meta = json.loads(result["metadata"].item())
        assert meta["pion_extra_pe"] == pytest.approx(x[2] @ extra)
        np.testing.assert_allclose(result["inclusive"][:, 1], f + extra)
        np.testing.assert_array_equal(result["hadronic"], unmodified)
        np.testing.assert_array_equal(result["before_interior"], x[4])
        np.testing.assert_array_equal(fit.momentum_incoming, x[4])
        np.testing.assert_array_equal(fit.pion_restored, restored)
