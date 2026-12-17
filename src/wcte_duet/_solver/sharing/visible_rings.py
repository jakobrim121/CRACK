"""Extended measured photon model with conditional verification of a weak time front."""

from time import process_time
import numpy as np


def fit_hits(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    pmt_id_space="wcte",
    event_id=0,
    prompt_window_ns=None,
    min_early_charge_pe=15.0,
):
    """Decide whether weak groups survive timing, visibility and reflection checks."""
    from .exposure_search import fit_hits as reconstruct

    visibility = "transfer_time"
    offers = {}

    def save(registered, store, detail, after):
        from .visible_choice import prepare

        prepare(offers, registered, store, detail, after)

    from wcte_duet.support import apply

    old, detail, comparison = reconstruct(
        pmt_ids,
        charges_pe,
        times_ns,
        incoming_particle=incoming_particle,
        pmt_id_space=pmt_id_space,
        event_id=event_id,
        prompt_window_ns=prompt_window_ns,
        min_early_charge_pe=min_early_charge_pe,
        _review=save,
    )
    start = process_time()
    P = old["fractions"]
    ids = old["pmt_ids"]
    charge = old["charges"]
    updated = old
    selection = detail["selected"]
    post = dict(applied=False)
    if incoming_particle == "muon":
        post["reason"] = "tagged muon"
    elif P.shape[1] < 3:
        post["reason"] = "less than two groups"
    elif len(np.unique(ids)) != len(ids):
        post["reason"] = "multiple digits per PMT"
    else:
        from ..optics.model.detector.wctering.seeding.io import prepare_event_arrays
        from ..optics.model.detector.wctering.likelihood.geometry import (
            active_geometry,
        )
        from ..optics.reviews.photon_partition import photon_numbers
        from ..light.supported_coherence import infer

        event = prepare_event_arrays(
            event_id,
            np.asarray(pmt_ids),
            np.asarray(charges_pe),
            np.asarray(times_ns),
            mapped_pmt_ids=pmt_id_space == "wcte",
            prompt_window_ns=prompt_window_ns,
        )
        np.testing.assert_array_equal(ids, event.pmt_ids)
        np.testing.assert_array_equal(charge, event.charges_pe)
        np.testing.assert_array_equal(old["input_indices"], event.input_indices)
        active, pos, _ = active_geometry()
        order = {int(t): j for j, t in enumerate(active)}
        X = pos[[order[int(t)] for t in ids]] * 0.001
        d = infer(
            charge,
            event.times_ns,
            ids,
            X,
            P,
            event.timing_selection["prompt_window_ns"],
            photon_numbers(charge),
        )
        info = d["choices"]["late"]
        test = info["32"]["conditional"]
        post.update(
            reason="supported pulse",
            evidence=d,
            test_probability=test,
            condition_support=True,
        )
        if test < 0.5:
            j = 1 + d["index"]
            A = P.copy()
            A[:, 0] += A[:, j]
            A = np.delete(A, j, axis=1)
            A, summary = apply(A, ids)
            assert summary["removed"] == 0
            np.testing.assert_allclose(A.sum(1), 1.0, rtol=0.0, atol=1.0e-10)
            updated = dict(
                old, fractions=A, hard_labels=A.argmax(1), shared_charge_pe=A * charge[:, None]
            )
            selection = dict(
                family="pulse_review_" + selection["family"],
                count=A.shape[1] - 1,
                assigned_prompt_pmts=summary["counts"],
            )
            post.update(applied=True, reason="insufficient time support", removed_column=j)
    post["cpu_s"] = process_time() - start
    report = dict(detail["reflections"], pulse=post)
    newdetail = dict(
        detail, selected=selection, pre_pulse_selection=detail["selected"], reflections=report
    )
    preceding = updated
    stamp = process_time()
    alternative = None
    if offers and updated["fractions"].shape[1] >= 3:
        from .visible_choice import judge

        alternative = judge(offers, updated, False, post, visibility)
    review = dict(applied=False, evidence=offers.get("exposure"))
    if alternative is not None:
        A, info = apply(alternative, ids)
        if info["removed"] or A.shape[1] != 2:
            raise RuntimeError("Single group lost reporting support")
        np.testing.assert_allclose(A.sum(1), 1.0, rtol=0.0, atol=1.0e-9)
        updated = dict(
            preceding,
            fractions=A,
            hard_labels=A.argmax(1),
            shared_charge_pe=A * charge[:, None],
        )
        review.update(applied=True, prior_family=selection["family"])
        newdetail["selected"] = dict(
            family="single_review_" + review["evidence"]["alternative"],
            count=1,
            assigned_prompt_pmts=info["counts"],
        )
    review["cpu_s"] = process_time() - stamp
    report["single_review"] = review
    previous = updated
    log = dict(applied=False, method=visibility, evidence=offers.get("visibility"))
    if "_visible" in offers:
        A, info = apply(offers.pop("_visible"), ids)
        if info["removed"] or A.shape[1] != 2:
            raise RuntimeError("Unsupported single proposal")
        np.testing.assert_allclose(A.sum(1), 1.0, rtol=0.0, atol=1.0e-9)
        updated = dict(
            previous, fractions=A, hard_labels=A.argmax(1), shared_charge_pe=A * charge[:, None]
        )
        newdetail["selected"] = dict(
            family="visible_" + log["evidence"]["alternative"],
            count=1,
            assigned_prompt_pmts=info["counts"],
        )
        log.update(applied=True, prior_family=selection["family"])
    report["visibility"] = log
    prev = updated
    detail = newdetail
    t0 = process_time()
    P = prev["fractions"]
    ids = prev["pmt_ids"]
    Q = prev["charges"]
    selected = detail["selected"]
    note = dict(applied=False)
    result = prev
    if incoming_particle == "muon":
        note["reason"] = "tagged muon"
    elif P.shape[1] != 2:
        note["reason"] = "requires one measured group"
    elif len(np.unique(ids)) != len(ids):
        note["reason"] = "multiple digits per PMT"
    else:
        from ..optics.model.detector.wctering.seeding.io import prepare_event_arrays
        from ..optics.model.detector.wctering.likelihood.geometry import (
            active_geometry,
        )
        from ..optics.reviews.photon_partition import photon_numbers
        from ..light.isolated_returns import recover

        ev = prepare_event_arrays(
            event_id,
            np.asarray(pmt_ids),
            np.asarray(charges_pe),
            np.asarray(times_ns),
            mapped_pmt_ids=pmt_id_space == "wcte",
            prompt_window_ns=prompt_window_ns,
        )
        np.testing.assert_array_equal(ev.pmt_ids, ids)
        np.testing.assert_array_equal(ev.charges_pe, Q)
        np.testing.assert_array_equal(ev.input_indices, prev["input_indices"])
        active, pos, _ = active_geometry()
        order = {int(t): j for j, t in enumerate(active)}
        X = pos[[order[int(t)] for t in ids]] * 0.001
        A, evidence = recover(
            Q,
            ev.times_ns,
            ids,
            X,
            P,
            ev.timing_selection["prompt_window_ns"],
            photon_numbers(Q),
            order_nodes=64,
            complete=True,
        )
        note.update(reason="isolated optical return", evidence=evidence)
        if evidence["n"]:
            np.testing.assert_allclose(A.sum(1), 1.0, rtol=0.0, atol=1.0e-10)
            assert np.all(A[:, 1] >= P[:, 1] - 1.0e-10)
            result = dict(
                prev, fractions=A, hard_labels=A.argmax(1), shared_charge_pe=A * Q[:, None]
            )
            selected = dict(selected, assigned_prompt_pmts=[int(np.sum(A[:, 1] > 1.0e-10))])
            note.update(applied=True)
    note["cpu_s"] = process_time() - t0
    return (
        result,
        dict(detail, selected=selected, reflections=dict(detail["reflections"], isolated=note)),
        comparison,
    )
