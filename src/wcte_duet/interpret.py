"""Translate solver hypotheses into one measured event.

Start the hadronic and optical reviews from the same pulse order. Keep the
initial hadronic estimate for independent optical checks. The position
calculation cannot change the optical search or the event decision.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .entry import forward_fraction
from .readout import Partition, resolve, review_optics
from .result import FitResult
from .settings import DEFAULT_PROTON_BEAM_SIGMA_MRAD
from .vertex import first_position, proton_endpoint, timed_endpoint


@dataclass(frozen=True)
class _Prompt:
    ids: NDArray
    charges: NDArray
    times: NDArray
    particle: str
    joint_shower: bool

    def resolve(self, mixed, hadronic, arc):
        return resolve(mixed, hadronic, self.charges, self.times, self.joint_shower, arc)


def _partition(view):
    return Partition(view["groups"]["fractions"], int(view["beam_column"] or 0))


def _companion(event, output, hadronic, optics):
    """Separate an optical companion from the beam, allowing a pion decay."""
    from ._solver.sharing.companion import exclude_secondary, review
    from ._solver.sharing.reciprocal_charge import redistribute

    ids, charges, prompt_times = event.ids, event.charges, event.times
    particle = event.particle
    flag = output["flux_tag"]
    split_support, split = None, False
    fractions, tag, action, column = review(
        ids,
        charges,
        prompt_times,
        particle,
        hadronic.fractions,
        hadronic.beam_column,
        optics.mixed.fractions,
        optics.mixed.beam_column,
        flag["supported"],
        output.get("decay_muon"),
    )
    # A removed muon must never turn a multi-group input into a new
    # single-track candidate. Eligibility uses the original counts.
    single_h = hadronic.count == 1 and hadronic.beam_column == 1
    single_m = optics.mixed.count == 1 and optics.mixed.beam_column == 1
    length = output.get("decay_length")
    # Agreement at the wider endpoint tolerance can identify a decay
    # without localizing its depth. Keep the incident estimate unless
    # a daughter is also resolved in the optical partition.
    wider = output.get("decay_basis") == "compatible_endpoints"
    can_split = single_m or (single_h and not wider)
    if length is not None and not flag["supported"] and can_split:
        from ._solver.beam.unbroken import one_event
        from ._solver.decay.decay_depth import allocate, scan

        with one_event():
            grid = scan(ids, charges, length)
        if grid is not None:
            incident, pair, split_support = allocate(
                ids,
                charges,
                hadronic.fractions if single_h else None,
                optics.mixed.fractions if single_m else None,
                grid,
            )
            if incident is not None and (not wider or pair is not None):
                fractions, action = incident, "pion"
            if pair is not None:
                optics = event.resolve(Partition(pair, 1), hadronic, optics.arc)
                split = True
    if tag and action == "unchanged":
        from ._solver.sharing.incident_exchange import review_beam

        fractions = review_beam(particle, ids, charges, prompt_times, fractions, tag)
    if tag:
        fractions = redistribute(fractions, charges)
    if action == "conversion":
        fractions, tag = exclude_secondary(fractions, tag, column)
    return Partition(fractions, tag), optics, action, column, split_support, split


def _optical_support(event, previous_hadronic, original, final, hadronic, action):
    """Test an extra charged component or a companion below the light margin."""
    from ._solver.sharing.optical_support import expanded, too_faint
    from ._solver.sharing.reciprocal_charge import redistribute

    ids, charges, prompt_times = event.ids, event.charges, event.times
    particle = event.particle
    # Keep the two tests independent of the timing exchange.
    # Both use the light on which their own hypotheses were fitted.
    proposal = None
    if hadronic.count > final.count:
        reference = hadronic
        if action == "unchanged":
            reference = Partition(
                redistribute(previous_hadronic.fractions, charges),
                previous_hadronic.beam_column,
            )
        proposal = expanded(
            reference.fractions,
            reference.beam_column,
            final.fractions,
            final.beam_column,
            ids,
            charges,
        )
    if proposal is not None:
        final = Partition(*proposal)
        return final, "supported_tracks"
    elif hadronic.count == 1 and too_faint(
        ids,
        charges,
        prompt_times,
        particle,
        previous_hadronic.fractions,
        previous_hadronic.beam_column,
        original.fractions,
        original.beam_column,
    ):
        f = final.fractions
        u = final.beam_column
        final = Partition(np.column_stack((f[:, 0] + f[:, 3 - u], f[:, u])), 1)
        return final, "below_margin"
    return final, "unchanged"


def _optical_review(event, output, original, hadronic, optics, action):
    """Review optical assignments independently of changes to the beam tag."""
    from ._solver.sharing.optical_exchange import refine

    ids, charges, times = event.ids, event.charges, event.times
    adjusted, changes = refine(
        ids,
        charges,
        times,
        event.particle,
        original.fractions,
        original.beam_column,
        optics.mixed.fractions,
        optics.mixed.beam_column,
    )
    before = Partition(adjusted, optics.mixed.beam_column)
    final, decision = before, "unchanged"
    if output["flux_tag"]["supported"] and not output.get("decay_candidate") and before.beam_column:
        final, decision = _optical_support(event, original, optics.mixed, before, hadronic, action)
    if changes or decision != "unchanged":
        optics = event.resolve(final, original, optics.arc)
    return optics, before, changes, decision


def _decay_alternative(event, output, hadronic):
    """Check whether a lone decay could also explain the proposed scatter."""
    from ._solver.vertices.prior_scatter import compare, redundant, shares_muon

    f, col = hadronic.fractions, hadronic.beam_column
    if not shares_muon(event.charges, f, col, output.get("decay_muon")):
        return None, None
    scores = compare(output["decay_length"], event.ids, event.charges)
    if not redundant(scores):
        return scores, None
    # A real scatter followed by decay can pass this test. Keep both results.
    return scores, Partition(np.column_stack((1.0 - f[:, col], f[:, col])), 1)


def _forward_fraction(event, hadronic):
    """What fraction of incident light is consistent with the entry cone?"""
    particle, ids, charges = event.particle, event.ids, event.charges
    forward = None
    if particle in ("pion", "proton") and hadronic.beam_column:
        from ._solver.beam.beam_kink import water

        positions, _, lookup, *_ = water(particle)
        # Read the geometry inside the same profile lock as the fit. Only
        # evaluate the check when every channel has a known tube position.
        if np.all((ids >= 0) & (ids < len(lookup))) and np.all(lookup[ids] >= 0):
            forward = forward_fraction(
                positions[lookup[ids]], charges, hadronic.fractions[:, hadronic.beam_column]
            )
    return forward


def interpret(
    output,
    times,
    particle,
    fixed_window,
    vertex_mode,
    proton_beam_sigma_mrad: float = DEFAULT_PROTON_BEAM_SIGMA_MRAD,
):
    """Return supported partitions, preserving the distinct event-level decisions."""
    from ._solver.normalized import channel_positions

    hadronic = _partition(output["inlet"])
    original = _partition(output["mixed_inlet"])
    rows = output["mixed_inlet"]["groups"]
    indices = rows["input_indices"]
    ids, charges = rows["pmt_ids"], rows["charges"]
    prompt_times = times[indices]
    shifted = bool(output["time_choice"]["changed"])
    bypass = ""
    if fixed_window:
        bypass = "manual prompt"
    elif particle == "muon":
        bypass = "muon control"
    elif shifted:
        bypass = "shifted prompt"
    elif len(np.unique(ids)) != len(ids):
        bypass = "multiple prompt entries per channel"

    def verify_rows(other):
        for key in ("pmt_ids", "input_indices", "charges"):
            if not np.array_equal(rows[key], other[key]):
                raise ValueError(f"Detector row mismatch in {key}")

    verify_rows(output["inlet"]["groups"])
    early = original
    joint_shower = False
    if not bypass:
        base = output["diagnostics"]["base"]["baseline"]["geometry_q"]["mixed"]
        joint_shower = base["joint_shower"]
        raw = base["pre_grouping"]
        verify_rows(raw)
        early = Partition(raw["fractions"], int(base["raw_beam_column"] or 0))
    optics = review_optics(
        ids=ids,
        charges_pe=charges,
        times_ns=prompt_times,
        positions_cm=channel_positions()[ids],
        early=early,
        original=original,
        hadronic=hadronic,
        joint_shower=joint_shower,
        bypass=bypass,
    )
    flag = output.get("flux_tag") if particle != "muon" and not fixed_window else None
    event = _Prompt(ids, charges, prompt_times, particle, joint_shower)
    previous_hadronic = hadronic
    action, column = "unchanged", 0
    refinements = ()
    before_support = optics.mixed
    optical_action = "unchanged"
    split_support, split = None, False
    if flag and not bypass:
        hadronic, optics, action, column, split_support, split = _companion(
            event, output, hadronic, optics
        )
        if previous_hadronic.beam_column and optics.mixed.count and not split:
            optics, before_support, refinements, optical_action = _optical_review(
                event, output, previous_hadronic, hadronic, optics, action
            )
        else:
            before_support = optics.mixed
    # The optical and hadronic reviews can split or trade pulses. Recheck
    # the actual distinct IDs on the final partitions, including manual gates.
    hadronic = hadronic.supported(ids)
    supported = optics.mixed.supported(ids)
    if supported is not optics.mixed:
        optics = resolve(supported, hadronic, charges, prompt_times, joint_shower, optics.arc)
        split = split and supported.count >= 2
        optical_action = "minimum_support"

    # Revisit the standard decision only after the ring assignments are
    # fixed. This evidence must not seed its own split or alter the strict tag.
    elastic_turn = None
    if (
        particle == "pion"
        and flag
        and not flag["supported"]
        and not bypass
        and hadronic.beam_column
        and hadronic.count >= 2
        and output.get("decay_candidate") is False
    ):
        from ._solver.tracks.motion_choices import full_range_elastic

        elastic_turn = full_range_elastic(output["diagnostics"])
        if elastic_turn is not None:
            flag = dict(flag, supported=True)

    decay_only_alternative = None
    prior_scatter_scores = None
    if (
        flag
        and flag["supported"]
        and not bypass
        and particle == "pion"
        and output.get("decay_candidate")
        and output.get("decay_length") is not None
        and hadronic.count > 1
    ):
        prior_scatter_scores, decay_only_alternative = _decay_alternative(event, output, hadronic)
    excess = None
    if (
        particle == "pion"
        and not bypass
        and flag
        and not flag["supported"]
        and not output.get("decay_candidate")
        and hadronic.beam_column
        and optics.mixed.beam_column
    ):
        from ._solver import detector_profile

        if not detector_profile.is_data():
            from .stopped_pion import excess_light

            excess = excess_light(
                ids,
                charges,
                hadronic.fractions[:, hadronic.beam_column],
                optics.mixed.fractions[:, optics.mixed.beam_column],
            )
    # Use the same charge field as the verified position study. The final
    # discrete pulse assignment is for reporting, not an input to this fit.
    endpoint = None
    if (
        vertex_mode != "basic"
        and particle == "pion"
        and flag
        and flag["supported"]
        and hadronic.beam_column
    ):
        endpoint = timed_endpoint(
            ids,
            charges,
            prompt_times,
            hadronic.fractions[:, hadronic.beam_column],
            search_bend=vertex_mode == "auto" and not bypass,
        )

    # Decide the event type, number of tracks and stopping diagnostics
    # first. The final charge transfer only operates within fixed groups.
    before_charge_balance = None
    if not bypass and hadronic.beam_column:
        from ._solver.sharing.discrete_balance import balance

        updated = balance(hadronic.fractions, charges)
        if not np.array_equal(updated, hadronic.fractions):
            before_charge_balance = hadronic
            hadronic = Partition(updated, hadronic.beam_column)
            if decay_only_alternative is not None:
                incoming = updated[:, hadronic.beam_column]
                decay_only_alternative = Partition(np.column_stack((1.0 - incoming, incoming)), 1)

    # A single stopping pion can illuminate the interior of its own cone.
    # Freeze multiplicities and decisions first. Preserve every assignment
    # to a resolved daughter, shower or competing hadronic track.
    before_interior = extra = None
    if (
        not bypass
        and particle == "pion"
        and flag
        and not flag["supported"]
        and not split
        # Even a daughter below the two-ring reporting threshold can
        # dominate the centre. Leave ambiguous decay candidates alone.
        and (split_support is None or split_support <= 0.5)
        and action in ("pion", "unchanged")
        and all(p.count == p.beam_column == 1 for p in (previous_hadronic, hadronic, optics.mixed))
    ):
        from ._solver.decay.pion_interior import recover

        changes = recover(
            ids,
            channel_positions()[ids],
            charges,
            prompt_times,
            hadronic.fractions[:, 1],
            previous_hadronic.fractions[:, 1],
            optics.mixed.fractions[:, 1],
            output.get("decay_muon"),
            output.get("decay_length"),
        )
        if changes is not None:
            restored, extra = changes
            if np.any(restored):
                before_interior = hadronic.fractions[:, 1]
                incident = before_interior + restored
                hadronic = Partition(np.column_stack((1.0 - incident, incident)), 1)

    candidate = (
        first_position(output, elastic_turn=elastic_turn)
        if particle in ("pion", "proton")
        else None
    )
    # The tag is independent of whether a vertex is available. Only read
    # additional proton positions after the event and rings are final.
    recovered = None
    review = None
    auto_proton = particle == "proton" and vertex_mode == "auto" and flag and flag["supported"]
    if auto_proton and candidate is None:
        base = output["diagnostics"]["base"]
        recovered = proton_endpoint(output.get("proton_path"), base.get("proton_range"))
    if auto_proton and not fixed_window:
        from ._solver.vertices.proton_trajectory import review_proton

        previous = candidate or recovered
        review = review_proton(
            ids,
            charges,
            prompt_times,
            hadronic,
            previous.position_cm if previous else None,
            candidate.source if candidate else recovered.method if recovered else None,
            proton_beam_sigma_mrad,
        )
    return FitResult(
        before_interior=before_interior,
        pion_extra=extra,
        vertex_mode=vertex_mode,
        proton_review=review,
        proton_endpoint=recovered,
        timed_endpoint=endpoint,
        before_charge_balance=before_charge_balance,
        negative_pion_excess=excess,
        incoming_forward_fraction=_forward_fraction(event, hadronic),
        vertex_candidate=candidate,
        elastic_continuation=elastic_turn is not None,
        prior_scatter_scores=prior_scatter_scores,
        decay_only_alternative=decay_only_alternative,
        input_indices=indices,
        pmt_ids=ids,
        charges_pe=charges,
        times_ns=prompt_times,
        hadronic=hadronic,
        original_mixed=original,
        mixed=optics.mixed,
        resolved=optics.resolved,
        sources=optics.sources,
        arc=optics.arc,
        pairs=optics.pairs,
        in_flight=bool(flag["supported"]) if flag else None,
        in_flight_strict=bool(flag["strict"]) if flag else None,
        shifted_prompt=shifted,
        decay_candidate=output.get("decay_candidate"),
        decay_path_cm=output.get("decay_length"),
        decay_muon_fraction=output.get("decay_muon"),
        decay_basis=output.get("decay_basis"),
        unreviewed_hadronic=previous_hadronic,
        companion_action=action,
        companion_column=column,
        decay_split_support=split_support,
        decay_split=split,
        optical_refinements=refinements,
        before_support=before_support,
        optical_action=optical_action,
    )
