"""Compare a short proton entrance and two measured pion-like charged arcs."""

from functools import lru_cache

import numpy as np

from .linked_pion_tracks import SurveyedInelasticPath


class BeamChart(SurveyedInelasticPath):
    def full(self, coordinates):
        parameters, jacobian, margin, gradient = super().full(coordinates)
        incoming = parameters[5] - np.cos(0.11)
        return parameters, jacobian, np.r_[margin, incoming], np.vstack([gradient, jacobian[5]])


@lru_cache(maxsize=1)
def grid():
    from scipy.stats import qmc

    return qmc.Sobol(13, scramble=True, seed=413).random_base2(10)


def observed_arcs(choice, ranked):
    from ..model.search.entrance_track import Aperture
    from .linked_pion_tracks import archived_paths
    from .simultaneous_turns import point

    port = Aperture()
    best = point(ranked[0], choice.event)
    limit = 3.0 * np.log(max(2, len(choice.q)))
    for row in ranked:
        if best - point(row, choice.event) > limit:
            break
        paths = archived_paths(row)
        if tuple(kind for kind, _ in paths) != ("proton",) * 3:
            continue
        primary, middle, tail = (path for _, path in paths)
        if (
            abs(primary[2] - port.z) <= 0.015
            and 0.90 <= primary[5] < np.cos(0.13)
            and primary[9] * primary[10] < 0.15
            and np.linalg.norm(primary[:2]) < port.radius + 0.006
            and min(middle[9] * middle[10], tail[9] * tail[10]) > 0.12
        ):
            return primary, middle, tail
    return None


def unit(direction):
    return direction / np.linalg.norm(direction)


def starts(choice, incumbent, paths, parts):
    from ..model.search.charge_probe import charge_state
    from ..model.search.charge_starts import recoil_start
    from ..model.search.entrance_track import Aperture
    from .finite_chains import factory
    from .joint_reaction import remainder
    from .local_interaction import direction_chart
    from ..model.bridge_soft_mesh.material import material
    from .value_only_receiver import kernel

    primary, middle, tail = paths
    aperture = Aperture()
    matter = [material(kind) for kind in parts]
    proton = matter[0]
    start_energy, middle_energy, tail_energy = (
        float(proton["energy_at"](1000.0 * path[9])) for path in paths
    )
    mass_ratio = matter[1]["mass"] / proton["mass"]
    span = np.array([p[9] * p[10] for p in paths])
    bases = [direction_chart(p[3:6]) for p in (middle, tail)]
    minimum = [float(m["energy_at"](m["margin_mm"])) for m in matter]
    response = np.log([choice.model.response, max(1.0, incumbent["_rates"][:, 0].sum())])
    width = float(np.log(np.radians(1.4)))
    model = factory(choice.event, choice.model.bg, parts, 3)
    measured = []
    for sample in grid():
        entrance = 0.4 * primary[:2] + 0.14 * (sample[:2] - 0.5)
        if entrance @ entrance >= 0.999 * aperture.radius**2:
            continue
        origin = np.r_[entrance, aperture.z]
        first = unit(np.array([0.0, 0.0, 1.0]) + np.r_[0.091 * (sample[2:4] - 0.5), 0.0])
        second = unit(middle[3:6] + 0.13 * (sample[4:6] - 0.5) @ bases[0])
        third = unit(tail[3:6] + 0.17 * (sample[6:8] - 0.5) @ bases[1])
        # Preserve the measured velocities as starting estimates when converting
        # optical opening angles to ranges for a different charged particle.
        energy = [
            start_energy * (0.49 + 0.53 * sample[8]),
            middle_energy * mass_ratio * (0.92 + 0.85 * sample[9]),
            tail_energy * mass_ratio * (0.62 + 0.68 * sample[10]),
        ]
        if any(
            not floor + 12.0 < e < table["energy"][-1] * 0.98
            for table, e, floor in zip(matter, energy, minimum, strict=True)
        ):
            continue
        lengths = [
            0.028 + 0.16 * sample[11],
            span[1] * (0.58 + 0.45 * sample[12]),
            span[2] * (0.43 + 0.43 * sample[8]),
        ]
        ranges = np.array(
            [0.001 * float(table["range_at"](e)) for table, e in zip(matter, energy, strict=True)]
        )
        lengths = np.minimum(lengths, 0.985 * ranges)
        arcs = np.column_stack(
            [
                np.stack([first, second, third]),
                np.zeros((3, 3)),
                ranges,
                lengths / ranges,
                np.full(3, width),
            ]
        )
        if any(
            remainder(a, np.r_[origin, p], [(b, np.r_[origin, q])]) < 0.0
            for a, b, p, q in zip(parts, parts[1:], arcs, arcs[1:])
        ):
            continue
        coordinates = np.r_[origin, arcs.ravel(), response]
        score = charge_state(model, coordinates, integrate=kernel)[0]
        if np.isfinite(score):
            measured.append((score, coordinates))

    basin = []
    for _, coordinates in sorted(measured, key=lambda item: -item[0]):
        location = coordinates[:2]
        lengths = coordinates[9:-2:9] * coordinates[10:-2:9]
        if any(
            np.linalg.norm(lengths - x) < 0.065 and np.linalg.norm(location - y) < 0.025
            for x, y in basin
        ):
            continue
        start = recoil_start(model, coordinates)
        if start is None or model.hardware_margin(start) <= 1.0e-6:
            continue
        basin.append((lengths, location))
        yield start
        if len(basin) == 8:
            return


def exact_paths(choice, incumbent, paths, parts):
    from ..model.search.beam_window_light import crosses_hardware
    from .causal_track_geometry import refit
    from ..model.charged_chain.chain_sources import paths as unpack
    from .indirect_light import extend
    from .joint_reaction import remainder
    from .linked_pion_tracks import matched_light
    from .receiver_dispersion import rescore
    from .simultaneous_turns import fit_joint, point

    rates = np.empty((len(choice.model.pos), 0))
    groups = np.empty(0, dtype=int)
    empty = rates, rates, groups, groups, {}, 0, (), rates.T
    candidates = []
    for i, start in enumerate(starts(choice, incumbent, paths, parts)):
        _, soft, _ = matched_light(choice, incumbent, parts, start)
        for light in (soft, empty) if i == 1 else (soft,):
            fit = fit_joint(choice, parts, start, light, "inelastic", inelastic_chart=BeamChart)
            if fit is not None and fit["count"] == 3:
                candidates.append(fit)
    for row in sorted(rescore(choice, candidates), key=lambda r: -point(r, choice.event))[:4]:
        timed = refit(choice, row, "inelastic", emission_times=True, material_chart=BeamChart)
        for state in (row, timed):
            if state is None or state["count"] != 3:
                continue
            geometry = [p for p, _ in unpack(state["parameters"][:-2])]
            if any(crosses_hardware(p) for p in geometry) or any(
                remainder(a, p, [(b, q)]) < 0.0
                for a, b, p, q in zip(parts, parts[1:], geometry, geometry[1:])
            ):
                continue
            yield state
            reflected = extend(choice, state)
            if reflected is not None and reflected["count"] == 3:
                yield reflected


def compare(choice, rows, particle):
    from .aperture_guided_recoil import pair_agrees
    from .calibrated_receiver_review import interleaving, profile
    from .receiver_dispersion import rescore
    from .shower_or_charged_chain import evidence
    from .simultaneous_turns import point
    from .within_module_pattern import measure

    if particle != "proton":
        return []
    event = choice.event
    ranked = sorted(rows, key=lambda r: -point(r, event))
    incumbent = ranked[0]
    if (
        incumbent["count"] != 3
        or "_template" not in incumbent
        or incumbent.get("resolved_ring_credit")
        or incumbent.get("visible_charge_credit")
    ):
        return []
    paths = observed_arcs(choice, ranked)
    if paths is None:
        return []
    cap = np.minimum(choice.q, 2.0)
    before = incumbent["fractions"]["prompt"][:, 1:]
    mass = cap @ before
    bright = mass >= 2.0 * choice.minimum
    if (
        np.count_nonzero(bright) != 2
        or cap @ incumbent["fractions"]["prompt"][:, 0] < 2.0 * choice.minimum
    ):
        return []
    before_total = before.sum(1)
    threshold = np.log(max(2, len(cap)))
    original_score = point(incumbent, event)
    alternatives = []
    for candidate in rescore(
        choice, list(exact_paths(choice, incumbent, paths, ("proton", "pion", "pion")))
    ):
        raw, outside, charge, timing = evidence(choice, incumbent, candidate)
        if (
            point(candidate, event) - original_score < 3.0 * threshold
            or raw < 3.0 * threshold
            or outside < 2.0 * threshold
            or charge <= 0.0
            or timing <= 0.0
        ):
            continue
        light = 1.0 - candidate["fractions"]["prompt"][:, 0]
        retained = cap @ np.minimum(before, light[:, None])
        if np.any(retained[bright] < 0.95 * mass[bright]) or cap @ np.minimum(
            before_total, light
        ) < 0.94 * (cap @ before_total):
            continue
        alternatives.append((raw, candidate))
    if not alternatives:
        return []
    active = choice.model.active
    layouts = interleaving(choice.model), (active // 100 + active % 100) % 2
    old_prediction = profile(choice, incumbent, layouts)
    old_pattern = measure(choice, incumbent)
    for raw, candidate in sorted(alternatives, key=lambda item: -point(item[1], event))[:3]:
        held = raw + profile(choice, candidate, layouts) - old_prediction
        if np.all(held > 2.0 * threshold) and pair_agrees(
            choice, incumbent, candidate, old_pattern
        ):
            recovered = cap @ np.maximum(
                0.0, incumbent["fractions"]["prompt"][:, 0] - candidate["fractions"]["prompt"][:, 0]
            )
            return [
                dict(
                    candidate,
                    label="mixed_hadron_history_" + candidate["label"],
                    mixed_hadron_history=dict(
                        raw_gain=raw, held_out=held.tolist(), recovered_capped_pe=float(recovered)
                    ),
                )
            ]
    return []
