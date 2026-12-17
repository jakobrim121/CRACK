"""Public momentum contracts and optical likelihood derivatives. No private events."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from wcte_duet import (
    EventInfo,
    FitResult,
    Momentum,
    Partition,
    estimate_momentum,
    fit_hits,
    save_result,
)
from wcte_duet.continuity import ArcReview
from wcte_duet.momentum import _combine_pulses, consistent


def example():
    n = 16
    pulses = np.column_stack([np.zeros(n), np.ones(n)])
    part = Partition(pulses, 1)
    return FitResult(
        input_indices=np.arange(n),
        pmt_ids=np.arange(n),
        charges_pe=np.ones(n),
        times_ns=np.linspace(0, 1, n),
        hadronic=part,
        mixed=part,
        original_mixed=part,
        resolved=part,
        sources=((1,),),
        arc=ArcReview("unchanged", np.zeros(n)),
        pairs=(),
        in_flight=False,
        in_flight_strict=False,
        shifted_prompt=False,
        info=EventInfo(0, "pion", "simulation", "wcte", (0.0, 15.0), False, n, n, 0, 0, n),
    )


def test_coalesce_and_count_distinct_pmts():
    ids, q, t, f = _combine_pulses(
        np.array([8, 3, 8, 3, 8]),
        np.array([3.0, 2.0, 4.0, 1.0, 1.0]),
        np.array([2.0, 7.0, 5.0, 4.0, 3.0]),
        np.array([0.0, 0.5, 1.0, 0.5, 0.5]),
    )
    np.testing.assert_array_equal(ids, [3, 8])
    np.testing.assert_allclose(q, [3, 8])
    np.testing.assert_allclose(q * f, [1.5, 4.5])
    np.testing.assert_array_equal(t, [4, 3])
    assert estimate_momentum(replace(example(), pmt_ids=np.repeat([7, 8], 8))) is None


def test_insufficient_incoming_light(tmp_path):
    result = replace(example(), min_pmts=17)
    assert estimate_momentum(result) is None
    out = tmp_path / "short.npz"
    save_result(out, replace(result, momentum_requested=True))
    assert estimate_momentum(out) is None
    with np.load(out, allow_pickle=False) as f:
        header = json.loads(f["metadata"].item())
        assert header["momentum_requested"] and header["momentum"] is None
    no_beam = replace(example(), hadronic=Partition(np.ones((16, 1)), 0))
    assert estimate_momentum(no_beam) is None
    with pytest.raises(ValueError, match="one identified"):
        estimate_momentum(no_beam, occupancy=True)


def test_unsupported_options():
    with pytest.raises(ValueError, match="pions and protons"):
        fit_hits([], [], [], incoming_particle="muon", fit_momentum=True)
    with pytest.raises(ValueError, match="slot_efficiency"):
        fit_hits([], [], [], incoming_particle="pion", slot_efficiency=True)
    with pytest.raises(ValueError, match="slot_efficiency"):
        estimate_momentum(example(), slot_efficiency="no")


def test_returned_momentum_and_replay(tmp_path, monkeypatch):
    from wcte_duet import api
    from wcte_duet._solver.beam import entrance_momentum

    # Use a deterministic fit to check all API and storage paths.
    value = Momentum(390.0, 274.0, 53.0, 43.0, 0.04, 40.0, True, True, True, True, False, False)
    original = example()
    live = np.arange(18)
    result = replace(
        original,
        info=replace(original.info, detector="wcte", incoming_particle="proton"),
        active_pmt_ids=live,
        proton_beam_sigma_mrad=5.0,
    )
    monkeypatch.setattr(
        api, "_configure", lambda detector, mask: np.testing.assert_array_equal(mask, live)
    )

    def solve(species, ids, q, t, share, **options):
        assert species == "proton" and options["single"]
        assert options["beam_sigma_mrad"] == 5.0
        np.testing.assert_array_equal(share, original.incoming)
        return replace(
            value,
            slot_efficiency=options["correct"],
            all_prompt=options["all_prompt"],
            occupancy=options["occupancy"],
        )

    monkeypatch.setattr(entrance_momentum, "fit", solve)
    actual = estimate_momentum(result)
    assert actual == value
    assert not estimate_momentum(result, slot_efficiency=False).slot_efficiency
    file = tmp_path / "saved.npz"
    save_result(file, replace(result, momentum=actual, momentum_requested=True))
    with np.load(file, allow_pickle=False) as z:
        assert json.loads(z["metadata"].item())["momentum"] == asdict(value)
        np.testing.assert_array_equal(z["active_pmt_ids"], live)
    assert estimate_momentum(file) == actual
    assert consistent(actual, estimate_momentum(file, all_prompt=True))
    assert estimate_momentum(file, occupancy=True).occupancy
    assert not consistent(None, actual)
    with pytest.raises(ValueError, match="differs"):
        estimate_momentum(file, active_pmt_ids=np.arange(17))


@pytest.mark.parametrize("occupancy", [True, False])
def test_time_and_charge_derivatives(occupancy):
    from wcte_duet._solver.beam.entrance_momentum import _conditioned_loss

    rays = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.69, 1200.0, 1.0]])
    pos = np.array([[75.0, 0.0, 100.0], [0.0, 80.0, 100.0], [0.0, -85.0, 100.0]])
    normals = -pos / np.linalg.norm(pos, axis=1)[:, None]
    charge = np.array([2.0, 1.0, 0.0])
    times = np.array([7.0, 6.0, 0.0])

    def cost(a):
        x = rays.copy()
        x[0, :7] += a[:7]
        x[0, 7] *= np.exp(a[7])
        x[0, 8] += a[8]
        return _conditioned_loss(
            x,
            pos,
            normals,
            charge,
            times,
            0.02 + a[9],
            np.ones(3),
            0.005,
            True,
            np.empty((0, 0)),
            occupancy,
        )

    _, g, pedestal, _ = cost(np.zeros(10))
    step = 1.0e-6
    numeric = [(cost(d)[0] - cost(-d)[0]) / (2 * step) for d in step * np.eye(10)]
    np.testing.assert_allclose(np.r_[g[0], pedestal], numeric, atol=2.0e-6, rtol=1.0e-5)


def test_momentum_uses_pre_recovery_input_in_memory_and_on_disk(tmp_path, monkeypatch):
    from wcte_duet import api
    from wcte_duet._solver.beam import entrance_momentum

    old = np.linspace(0.23, 0.98, 16)
    result = replace(example(), before_interior=old, pion_extra=np.zeros_like(old))
    monkeypatch.setattr(api, "_configure", lambda *args: None)
    inputs = []

    def record(species, ids, q, t, share, **options):
        inputs.append(share.copy())

    monkeypatch.setattr(entrance_momentum, "fit", record)
    path = tmp_path / "recovered.npz"
    save_result(path, result)
    estimate_momentum(result)
    estimate_momentum(path)
    estimate_momentum(path, all_prompt=True)
    np.testing.assert_array_equal(inputs[0], old)
    np.testing.assert_array_equal(inputs[1], old)
    np.testing.assert_array_equal(inputs[2], np.ones_like(old))
