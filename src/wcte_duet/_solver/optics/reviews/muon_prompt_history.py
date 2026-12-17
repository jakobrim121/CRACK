"""Profile finite incoming muons using optical and surveyed entrance starts."""


def compare(choice, optical, geometry):
    """Compare stopping and crossing muons with a common detector likelihood."""
    from .finite_daughter import geometry_fit, seeds

    # The Cherenkov angle and the measured light set the starting range.
    # A stopping endpoint and a freely fitted endpoint are separate hypotheses.
    for _, species, path, stops in seeds(choice, optical, 1, (geometry, 0), particles=("muon",)):
        candidate = geometry_fit(choice, optical, 1, species, path, stops)
        if candidate is not None:
            candidate["label"] = "incoming_muon_" + candidate["label"]
            yield candidate


def from_aperture(choice, *, compare_bends):
    """Compare continuous and deflected muons against the same detected light."""
    from .short_kink import matched

    # The fast range scan is for the direct charged track. Independent
    # light remains in the detector-likelihood competition.
    beam, state, _, evidence = choice.finite_primary("muon", delta_scale=0.0)
    if beam is None:
        return
    groups = ((0,),) if evidence["count"] else ()
    result = matched(choice, beam, state, groups, "beam_muon")
    if result is None:
        return
    parameters = state["parameters"]
    transport = (("muon",), parameters)
    result.update(
        particles=transport[0],
        parameters=parameters,
        order=evidence["order"],
        _transport=transport,
    )
    yield result
    halo = with_knockon_light(choice, result)
    if halo is not None:
        yield halo
    full = through_threshold(choice)
    if full is not None:
        yield full
    if not groups or not compare_bends:
        return

    from .finite_chains import refine
    from .short_kink import starts
    from .smooth_beam_core import fit as fit_smooth

    smooth, state, _, smooth_evidence = fit_smooth(
        choice.event, choice.model.bg, evidence, budget=48
    )
    if smooth is not None and smooth_evidence["count"] == 1:
        result = matched(choice, smooth, state, ((0, 1),), "beam_muon_smooth")
        if result is not None:
            parameters = state["parameters"]
            result.update(
                particles=("muon", "muon"),
                parameters=parameters,
                order=smooth_evidence["order"],
                _transport=(("muon", "muon"), parameters),
            )
            yield result

    # Retain separate break-position or direction basins in the same muon.
    # The chain's shared start, energy, and flight clock constrain the split.
    screened = starts(
        choice,
        "muon",
        evidence,
        split_fractions=(0.045, 0.08, 0.14, 0.22, 0.32, 0.47, 0.63, 0.76, 0.86, 0.93),
        angle_offsets=(0.05, 4.0, 11.0, 26.0),
    )
    if not screened:
        return
    best = screened[0]
    basins = [best]
    for row in screened[1:]:
        if all(
            abs(row[3] - old[3]) > 0.16 or row[2][12:15] @ old[2][12:15] < 0.978 for old in basins
        ):
            basins.append(row)
        if len(basins) == 3:
            break
    for start in basins:
        candidate = refine(choice, start, visibility_probability=True, resolved_turn=True)
        if candidate is not None:
            candidate["label"] = "beam_muon_kink_" + candidate["label"]
            yield candidate


def from_residual_ridges(choice, optics):
    """Seed muon bends from timed residual light beyond trial endpoints."""
    from .beam_endpoint_grid import compare

    measured = [(0.0, geometry, template) for geometry, template in optics.values()]
    candidates, _ = compare(
        choice,
        "muon",
        measured,
        receiver_screen=True,
        selected_gate=True,
        preserve_species=True,
        lineage_union=True,
        starts_per_family=2,
        child_particles=("muon",),
    )
    for candidate in candidates:
        candidate["label"] = "beam_muon_endpoint_" + candidate["label"]
        yield candidate


def through_threshold(choice):
    """Render a muon from the aperture to its water exit or Cherenkov threshold."""
    from .short_kink import matched
    from .value_seed_beam_candidate import fit

    beam, state, _, evidence = fit(
        choice.event,
        choice.model.bg,
        "muon",
        budget=56,
        delta_scale=0.0,
        full_extent=True,
    )
    if beam is None:
        return None
    groups = ((0,),) if evidence["count"] else ()
    trial = matched(choice, beam, state, groups, "beam_muon_full_extent")
    if trial is not None:
        parameters = state["parameters"]
        trial.update(
            particles=("muon",),
            parameters=parameters,
            order=evidence["order"],
            _transport=(("muon",), parameters),
        )
    return trial


def with_knockon_light(choice, result):
    """Compare the fitted muon with its predicted sub-threshold electron halo."""
    from dataclasses import replace

    import numpy as np

    from ..model.delta_coupled.analytic_knockon import render
    from ..model.search.physical_pulse import wavefront

    path = result["parameters"][:-2]
    coordinates = choice.model.pos, choice.model.normals, path, "muon"
    halo, _ = render(*coordinates, result["order"])
    halo = np.maximum(halo, 0.0)
    total = halo.sum()
    if not np.isfinite(total) or total <= 1.0e-12:
        return None
    gain = np.exp(result["parameters"][-2])
    clock, intensity, _ = wavefront(*coordinates, order=8)
    # Below-margin knock-on electrons are short compared with the muon.
    # Time the light within the same along-track interval as the parent.
    strength = intensity.sum(0)
    mean = np.divide(
        (clock * intensity).sum(0),
        strength,
        out=clock[0].copy(),
        where=strength > 1.0e-30,
    )
    template = result["_template"]
    revised = replace(
        template,
        label="knockon_" + result["label"],
        shapes=np.vstack([template.shapes, halo / total]),
        center=np.column_stack([template.center, mean]),
        amplitudes=np.r_[result["ring_amplitudes"], gain * total],
        time_groups=np.r_[template.time_groups, template.time_groups[0]],
        intensity_groups=np.r_[template.intensity_groups, template.intensity_groups[1]],
    )
    candidate = choice.fit(revised, fixed_ratios=True, initial_clocks=result["clocks"])
    if candidate is not None:
        candidate.update(
            (key, result[key]) for key in ("particles", "parameters", "order", "_transport")
        )
    return candidate
