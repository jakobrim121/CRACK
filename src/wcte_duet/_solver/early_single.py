"""Run one analytic fit, using a preceding pulse to constrain the prompt tracks."""

from wcte_duet.settings import merge_angle, minimum_pmts
from . import detector_profile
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
    """Keep the reporting gate and input indexing fixed. Use earlier pulses only as evidence."""
    from .optics.api import fit_hits as reconstruct
    from .optics.model.detector.wctering.seeding.io import prepare_event_arrays

    if pmt_id_space not in ("wcsim", "wcte") or incoming_particle not in ("muon", "proton", "pion"):
        raise ValueError("Unknown PMT mapping or particle")
    if not np.isfinite(min_early_charge_pe) or min_early_charge_pe < 0:
        raise ValueError("The auxiliary charge floor must be nonnegative and finite.")
    ids = np.asarray(pmt_ids)
    if ids.shape == (0,):
        ids = ids.astype(np.int64)
    args = ids, np.asarray(charges_pe), np.asarray(times_ns)

    def prepare(window):
        return prepare_event_arrays(
            event_id, *args, mapped_pmt_ids=pmt_id_space == "wcte", prompt_window_ns=window
        )

    def run(window):
        return reconstruct(
            *args,
            incoming_particle=incoming_particle,
            pmt_id_space=pmt_id_space,
            event_id=event_id,
            prompt_window_ns=window,
            clock_decimals=3 if detector_profile.is_data() else None,
            min_track_pmts=minimum_pmts(),
            track_merge_angle_deg=merge_angle(7.0 if incoming_particle == "muon" else 3.0),
        )

    gate = prompt_window_ns
    note = dict(applied=False, early_pe=0.0, early_digits=0, removed=0)
    if gate is None and incoming_particle != "muon" and len(ids):
        nominal = prepare(None)
        window = nominal.timing_selection.get("prompt_window_ns")
        if window is not None:
            lo, hi = map(float, window)
            if np.any((args[2] < lo) & (args[2] >= lo - 8.0) & (args[1] > 0.0)):
                wider = (lo - 8.0, hi)
                aux = prepare(wider)
                keep = aux.times_ns < lo
                note.update(
                    early_digits=int(keep.sum()), early_pe=float(aux.charges_pe[keep].sum())
                )
                if (
                    keep.any()
                    and note["early_pe"] >= min_early_charge_pe
                    and len(np.unique(aux.pmt_ids)) == len(aux.pmt_ids)
                    and len(nominal.pmt_ids) >= minimum_pmts()
                ):
                    gate = wider
                    note.update(applied=True, nominal_gate=[lo, hi], search_gate=list(wider))
    fit, detail, comparison = run(gate)
    if note["applied"]:
        ix = np.searchsorted(fit["input_indices"], nominal.input_indices)
        for key, value in [
            ("input_indices", nominal.input_indices),
            ("pmt_ids", nominal.pmt_ids),
            ("charges", nominal.charges_pe),
        ]:
            np.testing.assert_array_equal(fit[key][ix], value)
        f = fit["fractions"][ix]
        support = np.count_nonzero(f[:, 1:] > 1.0e-10, axis=0)
        accepted = support >= minimum_pmts()
        note.update(
            search_selected=detail["selected"],
            nominal_assigned_tubes=support.tolist(),
            retained=[int(i) for i in np.flatnonzero(accepted)],
            removed=int((~accepted).sum()),
        )
        if not accepted.all():
            f = np.column_stack((f[:, 0] + f[:, 1:][:, ~accepted].sum(1), f[:, 1:][:, accepted]))
        np.testing.assert_allclose(f.sum(1), 1.0, atol=1.0e-10, rtol=0.0)
        fit = dict(
            fit,
            pmt_ids=nominal.pmt_ids,
            input_indices=nominal.input_indices,
            charges=nominal.charges_pe,
            fractions=f,
            hard_labels=f.argmax(1),
            shared_charge_pe=nominal.charges_pe[:, None] * f,
        )
        detail = dict(
            detail,
            selected=dict(
                family=detail["selected"]["family"],
                count=f.shape[1] - 1,
                assigned_prompt_pmts=support[accepted].tolist(),
            ),
        )
    detail = dict(detail, early_pulses=note)
    return fit, detail, comparison
