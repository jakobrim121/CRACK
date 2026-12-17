"""Detector-relative 15 ns selection and separate delayed-flash evidence.
Use explicit windows as supplied. The original overlay entry remains available.
"""

import numpy as np
from ..time_islands import survey, mode, select, earlier
from ..decay.delayed_site import possible, measure as delayed
from ..selection.delsite_rules import decisions, decay_basis
from ..beam.unbroken import one_event, measure as smooth
from ..decay.decay_chain import measure as two_body
from .entrance_readouts import view
from ..beam.mass_bend import measure as massive
from ..tracks.emitting_chord import measure as middle
from ..tracks.terminal_sweep import measure as terminal
from ..selection.chord_proof_rules import options as insert
from ..selection.endsweep_rules import options as append


def additional(out, sp, times, changed):
    original = out["overlay"]
    g = original["groups"]
    b = original["beam_column"]
    F = g["fractions"]
    if changed or not b or sp == "muon" or F.shape[1] != 3 or g is not out["entrance"]["groups"]:
        return original, None
    Z = out["diagnostics"]["base"]
    fit = massive(Z, sp, times)
    if not fit:
        return original, None
    for fn, policy, key, label in [
        (middle, insert, "proof_attach_search", "middle"),
        (terminal, append, "sweep_single_strong", "terminal"),
    ]:
        a = fn(Z, sp, times, F, b, fit[0])
        if a:
            _, modes = policy(*a, F, b, g["pmt_ids"], g["charges"])
            if key in modes:
                Y, t = modes[key]
                assert b == t and np.array_equal(Y[:, 1:3], F[:, 1:3])
                return view(g, Y, t), label
    return original, None


def anchor(raw, q, t, space, search=None):
    """Locate prompt light, allowing a weaker flash before a bright decay.

    Return an optional gate override, timing evidence and expected input rows.
    An unspecified gate preserves the optical engine's normal peak search.
    """
    mapping, positions = survey()
    ids = np.asarray(raw, dtype=int)
    if space == "wcsim":
        ids = np.where(
            (ids >= 0) & (ids < len(mapping)), mapping[np.clip(ids, 0, len(mapping) - 1)], -1
        )
    elif space != "wcte":
        raise ValueError("pmt_id_space must be wcsim or wcte")
    valid = (
        (ids >= 0)
        & (ids < len(positions))
        & np.isfinite(positions[np.clip(ids, 0, len(positions) - 1), 0])
    )
    charge = np.asarray(q, float)
    times = np.asarray(t, float)
    valid &= (charge > 0) & np.isfinite(charge) & np.isfinite(times)
    # An external trigger localizes the prompt burst even if the brightest
    # light is a delayed decay. Keep the full input for the decay review.
    seed = valid if search is None else valid & (times >= search[0]) & (times < search[1])
    if not seed.any():
        return search, {}, None
    stamp = mode(times[seed], charge[seed])
    prompt_rows = np.flatnonzero(valid & (times >= stamp - 8.0) & (times < stamp + 7.0))
    result, early_pulses = select(raw, charge, times, prompt_rows, space)
    if search is not None:
        # Keep the standard peak and its floating-point origin whenever
        # both searches select the same pulses. A change of just a few
        # ulps in the time limits can perturb competing optical minima.
        global_peak = mode(times[valid], charge[valid])
        standard = np.flatnonzero(
            valid & (times >= global_peak - 8.0) & (times < global_peak + 7.0)
        )
        if search[0] <= global_peak < search[1] and np.array_equal(standard, prompt_rows):
            return None, result, prompt_rows
        return (stamp - 8.0, stamp + 7.0), result, prompt_rows
    if earlier(result):
        history = []
        while True:
            start_ns = result["early"]["lo"]
            history.append(start_ns)
            search_rows = early_pulses[:, 0].astype(int)
            previous, previous_pulses = select(raw, charge, times, search_rows, space)
            if not earlier(previous):
                break
            assert previous["early"]["lo"] < start_ns - 15.0
            result, early_pulses = previous, previous_pulses
        result["history"] = history
        # The 30 ns separation cut limits the search for an earlier peak.
        # Once that peak is selected, the fit uses every valid pulse in its
        # reported 15 ns interval, including pulses beyond the search cut.
        chosen = np.flatnonzero(valid & (times >= start_ns) & (times < start_ns + 15.0))
        return [start_ns, start_ns + 15.0], result, chosen
    return None, result, prompt_rows


def decide(prior, sp, count, changed, tests):
    if sp == "muon":
        return None
    # A pion which scattered before decaying can also have a delayed
    # electron. Preserve an independently resolved second hadronic group.
    veto = not changed and sp == "pion" and count == 1 and tests.get("pion_firm") == -1
    extra = not changed and sp == "proton" and tests.get("proton_late") == 1
    tag = {k: bool((prior[k] or extra) and not veto) for k in ["supported", "strict"]}
    assert not tag["strict"] or tag["supported"]
    return dict(tag, decay=bool(veto), delayed=bool(extra))


def select_gate(
    pmt_ids,
    charges_pe,
    times_ns,
    incoming_particle,
    pmt_id_space,
    prompt_window_ns,
    prompt_search_ns=None,
):
    sp = incoming_particle
    window = prompt_window_ns
    data = {}
    chosen = None
    enabled = sp != "muon" and window is None
    if enabled:
        window, data, chosen = anchor(pmt_ids, charges_pe, times_ns, pmt_id_space, prompt_search_ns)
    changed = enabled and prompt_search_ns is None and window is not None
    return window, data, chosen, enabled, changed


def apply_stage(out, sp, times_ns, gate, pmt_ids, charges_pe, pmt_id_space) -> None:
    window, data, chosen, enabled, changed = gate
    g = out["overlay"]["groups"]
    if chosen is not None:
        assert np.array_equal(g["input_indices"], chosen)
    candidates = {}
    muon_light = None
    evidence = {}
    if enabled and not changed and possible(data.get("late", {})) and sp in ("pion", "proton"):
        Z = out["diagnostics"]["base"]
        with one_event():
            flight = smooth(Z, sp, times_ns)
            path = two_body(Z, sp, times_ns) if sp == "pion" else None
        f = flight[0] if flight else None
        p = path[0] if path else None
        if path:
            # Second column is the muon fraction under the decay hypothesis.
            muon_light = path[1][:, 1]
        evidence = delayed(
            pmt_ids, charges_pe, times_ns, g["input_indices"], pmt_id_space, sp, f, p
        )
        candidates = {sp + "_" + key: val for key, val in decisions(sp, evidence, f, p).items()}
    # A pion can scatter in water before it decays. Report independent
    # evidence for the decay, even if the prompt fit resolved several
    # trajectories. The veto in decide() still applies to single groups only.
    out["decay_basis"] = decay_basis(candidates)
    out["decay_candidate"] = (
        out["decay_basis"] is not None if sp == "pion" and enabled and not changed else None
    )
    out["decay_muon"] = muon_light if out["decay_candidate"] else None
    out["decay_length"] = float(p["length"]) if out["decay_candidate"] else None
    out["time_choice"] = dict(changed=changed, selected=window, automatic=enabled, clusters=data)
    out["window_tag"] = decide(out["overlay_tag"], sp, out["overlay"]["count"], changed, candidates)
    with one_event():
        out["connected"], out["added_track"] = additional(out, sp, times_ns, changed)
    out["diagnostics"]["late_position"] = evidence
