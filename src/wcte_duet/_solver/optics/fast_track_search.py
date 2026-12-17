"""Fit competing emission histories on one set of measured optical geometries."""

from contextlib import ExitStack
from time import process_time

import numpy as np
from scipy.optimize import minimize_scalar

from .counting import optical_sources_resolved, track_counting
from .track_reviews import ReviewContext
from .track_selection import choose


def diffuse(choice):
    """Profile the total yield of the gate-uniform, zero-ring hypothesis."""
    from .model.search.predictive_score import log_probabilities
    from .reviews.light_competition import Template

    m = choice.model
    times = np.empty((len(m.active), 0))

    def scores(x):
        intensity = np.exp(x) * m.bg
        return choice.selection.score(intensity[:, None], times)[0]

    peak = np.log(max(1.0, m.total))
    x = minimize_scalar(
        lambda a: -scores(a).sum(),
        bounds=(peak - 4.0, peak + 4.0),
        method="bounded",
        options={"xatol": 0.001},
    ).x
    q = log_probabilities(m.obs, np.exp(x) * m.bg, m.ix)[0]
    strength = float(np.exp(x))
    field = (strength * m.bg)[:, None]
    template = Template(
        "diffuse",
        m.bg[None, :],
        times,
        np.array([strength]),
        (),
        np.zeros(0, dtype=int),
        1,
        {},
        np.array([0]),
    )
    return dict(
        label="diffuse",
        amplitude=strength,
        count=0,
        dimension=1,
        clocks=[],
        neighborhoods=[],
        _template=template,
        _rates=field,
        charge_by_module=np.bincount(choice.modules, weights=q),
        joint_by_module=np.bincount(choice.modules, weights=scores(x)),
        fractions={"prompt": np.ones((len(m.ix), 1))},
    )


class StagedTrials(list):
    """The original hypotheses and the extension have the same sensor model."""

    def __init__(self, all_trials, original):
        super().__init__(all_trials)
        self.original = list(original)


def supported_winner(trials, event):
    from .corresponding_light import decision
    from .track_selection import choose
    from .reviews.expected_dice import partition
    from .reviews.photon_partition import photon_numbers
    from dataclasses import asdict

    extended = choose(trials, event)
    if not isinstance(trials, StagedTrials) or not trials.original:
        return (*extended, False)
    first = choose(trials.original, event)
    if first[0].shape == extended[0].shape:
        return (*extended, False)
    q = event.charges_pe
    photons = photon_numbers(q)
    weight = np.minimum(q, 2.0)
    left, right = [
        partition(p[0], photons, weight, event.pmt_ids) if p[0].shape[1] > 1 else p[0]
        for p in (first, extended)
    ]
    which, support = decision(left, right, q, track_counting.get().min_unique_pmts)
    _, selected, reports = (first, extended)[which]
    selected = dict(selected, support_decision=asdict(support), used_extension=bool(which))
    return (left, right)[which], selected, reports, True


def hypotheses(event, bank, particle, raw=None):
    """Build the diffuse, optical and charged-trajectory trial bank."""
    from .reviews.aperture_multiplicity_review import histories
    from .model.delta_coupled.coupled_model import Model
    from .reviews.light_competition import Competition, optical_template, short_lepton_templates
    from .reviews.threshold_light import bounded_shapes, soft_replacements, fit_replacement
    from .reviews.material_cone import paths_for_ridge, physical_variants
    from .model.detector.wctering.likelihood.geometry import common_background
    from .model.detector.wctering.seeding.beam_count import beam_cones, pair_cones

    model = Model(
        event.pmt_ids,
        event.charges_pe,
        common_background(bank[1]["vertices"][0]),
        ("muon",),
        4,
        2,
    )
    choice = Competition(event, model, prompt=True, module_charge=True, primary_models={})
    choice.retain_transport = True
    choice.fast_prompt = True
    choice.time_weight = 0.35
    choice.minimum = track_counting.get().min_track_pmts

    trials = [diffuse(choice)]
    reviews = ReviewContext(choice, particle)
    beam_muon = particle == "muon" and raw is not None and raw.get("prompt_window_ns") is not None
    # A beam-triggered muon can scatter or radiate. A pion or proton cannot
    # replace the independently tagged incident particle in an optical ridge.
    ridge_species = ("electron", "muon") if beam_muon else None
    if beam_muon:
        reviews.secondary_particles = ("electron",)
    optics = reviews.optics
    charged_by_shape = {}
    early_fit = None

    from .reviews.optical_calorimeter import sensitivity

    def register_sources(count, geometry, template):
        for ring in range(1, count + 1):
            field = template.shapes[ring].tobytes()
            reviews.optical_origins[field] = geometry, ring - 1
            reviews.calibration[field] = sensitivity(model, geometry, ring - 1)
            reviews.soft_by_shape[field] = bounded_shapes(model, geometry, template, ring)
            charged_by_shape[field] = paths_for_ridge(
                model, geometry, template, ring, ridge_species
            )

    def compare_shower_tracks(records):
        if particle not in ("pion", "proton"):
            return records
        from .reviews.track_birth import compare

        result = records + compare(choice, records, particle)
        if len(result) > len(records):
            return StagedTrials(result, records)
        return result

    def single_margin(records):
        from .reviews.simultaneous_turns import point

        score = [(point(t, event), t["count"]) for t in reviews.qualify(records)]
        one = max((s for s, k in score if k == 1), default=-np.inf)
        rival = max((s for s, k in score if k != 1), default=-np.inf)
        return one - rival

    def add(trial, transport=None):
        if trial is not None and all(
            r["gate_pmt_support"] >= track_counting.get().min_track_pmts
            for r in trial["neighborhoods"]
        ):
            if transport is not None:
                trial["_transport"] = transport
            elif trial.get("particles") and trial.get("parameters") is not None:
                trial["_transport"] = (trial["particles"], trial["parameters"])
            trials.append(trial)

    def test_template(template, transport=None):
        add(choice.fit(template, iterations=24), transport)
        for material in physical_variants(choice, template, charged_by_shape):
            add(material, transport)
        for group in template.core_groups:
            if len(group) != 1:
                continue
            column = group[0]
            options = reviews.soft_by_shape.get(template.shapes[column].tobytes(), ())
            if not options:
                continue
            controls = []
            for rival, keep in soft_replacements(template, column, options):
                ll = model.obs.score(rival.amplitudes @ rival.shapes, model.ix)[0]
                controls.append((ll, rival, keep))
            if controls:
                _, rival, keep = max(controls, key=lambda item: item[0])
                add(fit_replacement(choice, rival, keep), transport)

    for n, geometry in bank.items():
        if not optical_sources_resolved(geometry["axes"], geometry["vertices"]):
            continue
        template = optical_template(model, geometry, f"optical_{n}")
        if template is None:
            continue
        optics[n] = geometry, template
        register_sources(n, geometry, template)
        test_template(template)
        if n > 1:
            for ring in range(1, n + 1):
                for alternative in short_lepton_templates(
                    model, geometry, template, ring, flex_core=False
                ):
                    add(choice.fit(alternative, iterations=18))

    if particle in ("pion", "proton") and optics:
        from .reviews.short_kink import matched
        from .reviews.elastic_changes import compare as compare_elastic
        from .reviews.conversion_light import compare as compare_conversions
        from .reviews.finite_daughter import compare as compare_daughters
        from .reviews.value_seed_beam_candidate import fit as surveyed_primary

        beam, state, _, record = surveyed_primary(
            event, model.bg, particle, budget=56, delta_scale=0.0, beam_survey=True
        )
        if beam is None:
            beam, state, _, record = choice.finite_primary(particle, delta_scale=0.0)
        entry = (beam, state, None, record)
        reviews.beam_anchor = entry
        if beam is not None and record["count"] == 1:
            primary = matched(choice, beam, state, ((0,),), "short_primary")
            if primary is not None:
                primary.update(
                    parameters=state["parameters"],
                    particles=(particle,),
                    order=record["order"],
                )
                add(primary)
            for template in beam_cones(choice, beam, state, optics):
                test_template(template, ((particle,), state["parameters"]))
        ranked = [(0.0, g, t) for g, t in optics.values()]
        endpoints, kinks, _ = histories(choice, particle, ranked, starts_per_family=1)
        reviews.early_mechanical = endpoints + kinks
        for trial in endpoints + kinks:
            add(trial)
        pair = max(
            (r for r in endpoints if r["count"] == 2 and r.get("lineage_sections")),
            key=lambda r: r["charge"] + 0.35 * (r["joint"] - r["charge"]),
            default=None,
        )
        if pair is not None:
            for template in pair_cones(choice, pair, optics):
                test_template(template, (pair["particles"], pair["parameters"]))
        from .reviews.local_interaction import interactions

        for trial in interactions(choice, particle, (beam, state, None, record), pair):
            add(trial)
        for trial in compare_elastic(choice, particle, entry, trials):
            add(trial)
        from .reviews.interior_reaction import compare as interior_reactions

        trials.extend(interior_reactions(choice, entry, particle, optics))
        # A well separated single-track solution still competes with localized
        # conversion light and with a physical short hadron before ending the search.
        compared_conversions = False
        if single_margin(trials) > 2.0 * np.log(1000.0):
            stage = trials + compare_conversions(choice, trials, optics)
            stage.extend(compare_daughters(choice, stage, reviews.optical_origins))
            if single_margin(stage) > 2.0 * np.log(1000.0):
                from .reviews.late_hadron_recovery import eligible
                from .reviews.simultaneous_turns import point

                earlier = reviews.finish(stage, choose)
                chosen = choose(list(earlier), event)[1]
                if chosen["count"] != 1:
                    return compare_shower_tracks(earlier)
                incumbent = max(
                    (
                        row
                        for row in earlier
                        if row["count"] == 1 and row["label"] == chosen["family"]
                    ),
                    key=lambda row: point(row, event),
                    default=None,
                )
                if incumbent is None or not eligible(choice, incumbent, particle):
                    return compare_shower_tracks(earlier)
                early_fit = earlier, incumbent
            trials = stage
            compared_conversions = True
        from .reviews.scattering_modes import alternatives

        trials.extend(alternatives(choice, trials))
        if not compared_conversions:
            trials.extend(compare_conversions(choice, trials, optics))
        from .reviews.simultaneous_turns import compare as joint_turns

        trials.extend(joint_turns(choice, trials, optics))
        from .reviews.branch_emission import compare as outgoing_branches

        trials.extend(outgoing_branches(choice, trials, optics))
    from .reviews.movable_optical_ridges import refine as refit_ridges

    for n, geometry in refit_ridges(choice, bank):
        if not optical_sources_resolved(geometry["axes"], geometry["vertices"]):
            continue
        template = optical_template(model, geometry, "joint_ridges_" + str(n))
        if template is None:
            continue
        register_sources(n, geometry, template)
        test_template(template)
    if particle == "muon" and 1 in optics:
        from .reviews.muon_prompt_history import (
            compare as compare_muon,
            from_aperture,
            from_residual_ridges,
        )

        single = next((trial for trial in trials if trial["label"] == "optical_1"), None)
        if single is not None:
            trials.extend(compare_muon(choice, single, optics[1][0]))
        for trial in from_aperture(choice, compare_bends=2 in optics):
            add(trial)
        if 2 in optics:
            for trial in from_residual_ridges(choice, optics):
                add(trial)
            from .reviews.scattering_modes import alternatives

            # Unresolved scattering along the same muon can explain a
            # broad ring without a separate local turn.
            continuous = [
                trial
                for trial in trials
                if trial["count"] == 1
                and "_transport" in trial
                and all(species == "muon" for species in trial["_transport"][0])
            ]
            trials.extend(alternatives(choice, continuous))
    from .reviews.finite_daughter import compare as compare_daughters

    trials.extend(compare_daughters(choice, trials, reviews.optical_origins, ridge_species))
    if particle in ("pion", "proton"):
        from .reviews.residual_charged_track import compare as independent_segments

        trials.extend(independent_segments(choice, trials, optics))
        from .reviews.causal_track_geometry import compare as timed_geometry

        trials.extend(timed_geometry(choice, trials))
    final = reviews.finish(trials, choose)
    if beam_muon:
        from .reviews.muon_count_evidence import compare as compare_muon_count

        final = compare_muon_count(choice, final)
    if early_fit is None:
        return compare_shower_tracks(final)
    from .reviews.late_hadron_recovery import compare as check_recoil

    earlier, incumbent = early_fit
    return compare_shower_tracks(earlier + check_recoil(choice, incumbent, final))


def reconstruct_tracks(raw, event_id, particle):
    from .model.search.arc_render_cache import cached_arcs
    from .model.search.charge_starts import fixed_recoil
    from .model.search.geometry_cache import reuse_geometry
    from .model.search.physical_pulse import clock_values
    from .reviews.expected_dice import partition
    from .reviews.photon_partition import photon_numbers
    from .model.search.track_coordinates import adaptive_quadrature
    from .model.search.transport_panels import cached_panels
    from .model.detector.wctering.receiver.cache import event_cache
    from .model.detector.wctering.seeding.search import seeded_event

    start = process_time()
    with ExitStack() as scope:
        for manager in (
            event_cache(96),
            cached_arcs(True),
            fixed_recoil(True),
            reuse_geometry(True),
            clock_values(True),
            cached_panels(True),
            adaptive_quadrature(),
        ):
            scope.enter_context(manager)
        event, bank = seeded_event(raw, event_id)
        seed_cpu = process_time() - start
        ids = event.pmt_ids
        partitioned = False
        if 1 not in bank or len(np.unique(ids)) < track_counting.get().min_unique_pmts:
            shares = np.ones((len(ids), 1))
            selected = dict(family="insufficient_observable_light", count=0)
            reports = []
        elif len(np.unique(ids)) < len(ids) or not event.timing_selection.get("prompt_window_ns"):
            from .model.detector.wctering.seeding.analytic_count import eligible

            unique, inverse = np.unique(ids, return_inverse=True)
            valid = [
                (g["ll"] - 4 * n * np.log(max(len(ids), 2)), n, g)
                for n, g in bank.items()
                if eligible(g, n, unique, inverse, event.charges_pe)
            ]
            if valid:
                _, n, geometry = max(valid, key=lambda row: row[0])
                shares = geometry["posterior"].T.copy()
            else:
                n, shares = 0, np.ones((len(ids), 1))
            selected = dict(family="charge_only", count=n)
            reports = []
        else:
            trials = hypotheses(event, bank, particle, raw)
            if isinstance(trials, StagedTrials):
                shares, selected, reports, partitioned = supported_winner(trials, event)
            else:
                shares, selected, reports = choose(trials, event)
        if shares.shape[1] > 1 and not partitioned:
            shares = partition(
                shares,
                photon_numbers(event.charges_pe),
                np.minimum(event.charges_pe, 2.0),
                ids,
            )
    return (
        dict(
            input_indices=event.input_indices,
            pmt_ids=ids,
            charges=event.charges_pe,
            fractions=shares,
        ),
        dict(selected=selected, candidates=reports, truth_used=False),
        dict(
            track_evidence=dict(
                initializations=1,
                optical_cpu=seed_cpu,
                total_cpu=process_time() - start,
            )
        ),
    )
