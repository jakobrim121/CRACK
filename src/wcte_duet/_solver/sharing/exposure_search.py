"""Reconstruct the prompt light and account for reflected photons."""

from time import process_time
from ..fit_scope import replace_attribute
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
    _review,
):
    """Capture the selected hypothesis so the reflection fit can reuse it."""
    from ..early_single import fit_hits as original
    from wcte_duet.support import apply

    from ..optics import fast_track_search as search, track_selection
    from ..optics.reviews.light_competition import Competition
    from ..optics.reviews.expected_dice import partition
    from ..optics.reviews.photon_partition import photon_numbers

    init = Competition.__init__
    old = search.hypotheses
    choice = track_selection.choose
    store = {}
    registered = {}

    def start(ch, *a, **kw):
        init(ch, *a, **kw)
        store.setdefault("ch", ch)

    def capture(event, *a, **kw):
        store.clear()
        trials = old(event, *a, **kw)
        if trials:
            store.update(trials=trials, event=event)
        return trials

    def choose(rows, event):
        result = choice(rows, event)
        actual = store.get("trials")
        if actual is not None and (rows is actual or rows is getattr(actual, "original", None)):
            registered[id(rows)] = (rows, result)
        return result

    with (
        replace_attribute(search, "hypotheses", capture),
        replace_attribute(Competition, "__init__", start),
        replace_attribute(search, "choose", choose),
        replace_attribute(track_selection, "choose", choose),
    ):
        before, detail, meta = original(
            pmt_ids,
            charges_pe,
            times_ns,
            incoming_particle=incoming_particle,
            pmt_id_space=pmt_id_space,
            event_id=event_id,
            prompt_window_ns=prompt_window_ns,
            min_early_charge_pe=min_early_charge_pe,
        )
    t0 = process_time()
    ids = before["pmt_ids"]
    charge = before["charges"]
    base = before["fractions"]
    strict, prior = apply(base, ids)
    update = strict
    note = dict(applied=False, reason="no physical winner", old_support=prior)
    if incoming_particle == "muon":
        note["reason"] = "muon branch"
    elif detail["early_pulses"]["applied"]:
        note["reason"] = "expanded gate"
        if registered and "ch" in store and not prior["removed"]:
            early = detail["early_pulses"]
            chosen = early["search_selected"]
            bank = store["trials"]
            if not chosen.get("used_extension", True):
                bank = bank.original
            if id(bank) in registered:
                rows, selection = registered[id(bank)]
                if selection[1]["family"] == chosen["family"]:
                    from .prompt_distribution import fixed

                    action = fixed(
                        store["ch"],
                        rows,
                        selection,
                        store["event"],
                        before,
                        early,
                        note,
                        True,
                        source_times_ns=np.asarray(times_ns),
                    )
                    if action is not None:
                        update, _ = action
    elif prior["removed"]:
        note["reason"] = "nominal support correction"
    elif base.shape[1] > 1 and registered and "ch" in store:
        choice_row = store["trials"]
        if not detail["selected"].get("used_extension", True):
            choice_row = choice_row.original
        records, selection = registered[id(choice_row)]
        f, winner, report = selection
        assert winner["family"] == detail["selected"]["family"] and f.shape == base.shape
        assert store["ch"].event is store["event"]
        np.testing.assert_array_equal(ids, store["event"].pmt_ids)
        nums = photon_numbers(charge)
        cap = np.minimum(charge, 2.0)
        np.testing.assert_allclose(partition(f, nums, cap, ids), base, rtol=0.0, atol=1.0e-12)
        scene = store["ch"]
        from .contiguous_moments import solve

        answer = solve(scene, records, selection)
        if answer is not None:
            p, params = answer[:2]
            proposal = partition(p, nums, cap, ids)
            _, check = apply(proposal, ids)
            if not check["removed"]:
                update = proposal
                note.update(applied=True, reason="timed return", integration=params)
                from .marginal_charge import assign

                marginal = assign(scene.selection.obs, answer, nums, ids, cap, note)
                if marginal is not None:
                    update = marginal
                    note["reason"] = "timed return with PE marginalization"
            else:
                note["reason"] = "update would lose assigned support"
        else:
            note["reason"] = "grouping unavailable"
    checked, summary = apply(update, ids)
    assert summary["removed"] == 0
    np.testing.assert_allclose(checked.sum(1), 1.0, rtol=0.0, atol=1.0e-10)
    after = dict(
        before,
        fractions=checked,
        hard_labels=checked.argmax(1),
        shared_charge_pe=checked * charge[:, None],
    )
    selected = dict(
        detail["selected"], count=checked.shape[1] - 1, assigned_prompt_pmts=summary["counts"]
    )
    if prior["removed"]:
        selected = dict(
            family=selected["family"],
            count=selected["count"],
            assigned_prompt_pmts=summary["counts"],
        )
    note.update(new_support=summary, extra_cpu_s=process_time() - t0)
    if incoming_particle != "muon" and checked.shape[1] >= 2:
        _review(registered, store, detail, after)
    newdetail = dict(
        detail, selected=selected, prior_selection=detail["selected"], reflections=note
    )
    return after, newdetail, meta
