"""Quick checks of numerical resources, public inputs, and output contracts."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import wcte_duet
from wcte_duet import FitResult, Partition, fit_hits, save_result
from wcte_duet._solver.fit_scope import replace_attribute
from wcte_duet.continuity import ArcReview
from wcte_duet.integrity import verify_assets

ROOT = Path(wcte_duet.__file__).resolve().parent
SOLVER = ROOT / "_solver"


def test_all_packaged_assets():
    assert verify_assets() > 0


def test_import_path_is_unchanged():
    import sys

    from wcte_duet.api import _configure

    existing = list(sys.path)
    _configure("simulation")
    assert existing == sys.path


def test_no_source_rewriting():
    for path in SOLVER.rglob("*.py"):
        if "optics" in path.relative_to(SOLVER).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"exec", "eval"}, path.name


@pytest.mark.parametrize(
    "events,kwargs",
    [
        (([1, 2], [1], [1]), {}),
        (([1], [np.nan], [1]), {}),
        (([1], [1], [np.inf]), {}),
        (([1], [-1], [1]), {}),
        (([1.1], [1], [1]), {}),
        (([1], [1], [1]), {"detector": "wcte", "pmt_id_space": "wcsim"}),
        (([1], [1], [1]), {"prompt_window_ns": (20, 10)}),
    ],
)
def test_invalid_inputs_fail_before_engine_start(events, kwargs):
    with pytest.raises(ValueError):
        fit_hits(*events, incoming_particle="pion", **kwargs)


def test_scopes_restore_state_after_failure():
    class Base:
        value = 3

    class Local(Base):
        pass

    with pytest.raises(ArithmeticError):
        with replace_attribute(Local, "value", 2):
            with replace_attribute(Local, "value", 7):
                assert Local.value == 7
            assert Local.value == 2
            raise ArithmeticError
    assert "value" not in vars(Local)
    assert Local.value == 3


def test_charge_views_and_npz_round_trip(tmp_path):
    primary = Partition(np.array([[0.5, 0.5], [0.7, 0.3]]), 1)
    mixed = Partition(np.array([[0.2, 0.8], [0.1, 0.9]]), 1)
    result = FitResult(
        input_indices=np.array([5, 8]),
        pmt_ids=np.array([10, 17]),
        charges_pe=np.array([4.0, 9.0]),
        times_ns=np.array([2.0, 4.0]),
        hadronic=primary,
        original_mixed=primary,
        mixed=mixed,
        resolved=mixed,
        sources=((1,),),
        arc=ArcReview("accepted", np.array([0.3, 0.6])),
        pairs=(),
        in_flight=True,
        in_flight_strict=False,
        shifted_prompt=False,
    )
    np.testing.assert_allclose(result.incoming, [0.5, 0.3])
    np.testing.assert_allclose(result.mixed.charge_pe(result.charges_pe), [1.7, 11.3])
    np.testing.assert_array_equal(result.mixed_incoming, primary.fractions[:, 1])
    assert result.incoming_charge_pe == pytest.approx(4.7)
    from dataclasses import replace

    assert result.incoming_forward_consistent is None
    assert replace(result, incoming_forward_fraction=0.51).incoming_forward_consistent is True
    vertex = wcte_duet.VertexEstimate((2.0, -45.0, -104.0), "geometry", 8.75)
    result = replace(result, incoming_forward_fraction=0.50, vertex_candidate=vertex)
    assert result.incoming_forward_consistent is False
    assert result.in_flight and result.incoming_charge_pe == pytest.approx(4.7)
    output = tmp_path / "fit.npz"
    save_result(output, result)
    with np.load(output, allow_pickle=False) as event:
        header = json.loads(event["metadata"].item())
        assert header["sources"] == [[1]] and header["in_flight"]
        assert header["incoming_forward_fraction"] == 0.50
        assert header["incoming_forward_consistent"] is False
        assert header["vertex_candidate"]["position_cm"] == [2.0, -45.0, -104.0]
        assert header["vertex_candidate"]["angle_deg"] == 8.75
        np.testing.assert_array_equal(event["resolved"], mixed.fractions)
        np.testing.assert_array_equal(event["hadronic"], primary.fractions)
    with pytest.raises(FileExistsError):
        save_result(output, result)


def test_reject_nonconserving_charge():
    with pytest.raises(ValueError):
        Partition(np.array([[0.2, 0.9]]))
    with pytest.raises(ValueError):
        Partition(np.array([[1.0, 0.0]]), 2)


def test_decay_review_is_an_alternative(tmp_path):
    from dataclasses import replace

    full = Partition(np.array([[0.1, 0.2, 0.7], [0.2, 0.5, 0.3]]), 2)
    alternative = Partition(np.array([[0.3, 0.7], [0.7, 0.3]]), 1)
    result = FitResult(
        input_indices=np.array([1, 3]),
        pmt_ids=np.array([250, 500]),
        charges_pe=np.array([3.0, 4.0]),
        times_ns=np.array([1.0, 3.0]),
        hadronic=full,
        original_mixed=full,
        mixed=full,
        resolved=full,
        sources=((1,), (2,)),
        arc=ArcReview("unchanged", np.zeros(2)),
        pairs=(),
        in_flight=True,
        in_flight_strict=True,
        shifted_prompt=False,
        decay_candidate=True,
        prior_scatter_scores=(-4.0, -1.0),
        decay_only_alternative=alternative,
    )
    assert result.in_flight and result.in_flight_strict
    assert result.has_prompt_hits and result.in_flight_reviewed is False
    assert result.hadronic.count == 2 and result.decay_only_alternative.count == 1
    np.testing.assert_array_equal(result.incoming, alternative.fractions[:, 1])
    assert result.incoming_charge_pe == pytest.approx(3.3)
    assert replace(result, decay_only_alternative=None).in_flight_reviewed
    assert replace(result, in_flight=None).in_flight_reviewed is None
    path = tmp_path / "alternative.npz"
    save_result(path, result)
    with np.load(path, allow_pickle=False) as npz:
        info = json.loads(npz["metadata"].item())
        assert info["in_flight"] and info["has_prompt_hits"] and not info["in_flight_reviewed"]
        np.testing.assert_array_equal(npz["hadronic"], full.fractions)
        np.testing.assert_array_equal(npz["decay_only_alternative"], alternative.fractions)
