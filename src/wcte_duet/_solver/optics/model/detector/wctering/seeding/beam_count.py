"""Compare cone and surveyed finite-beam hypotheses on the same detector readout."""

import numpy as np


def beam_cones(choice, beam, state, optics):
    from wcte_duet._solver.optics.model.charged_chain.chain_sources import paths
    from wcte_duet._solver.optics.reviews.light_competition import Template
    from wcte_duet._solver.optics.model.search.physical_pulse import components
    from wcte_duet._solver.optics.model.bridge_soft_mesh.source import trajectory
    from wcte_duet._solver.optics.counting import optical_sources_resolved

    rates, centers = components(
        choice.event, beam, state, separate_knockon=True, all_receivers=True
    )
    amplitudes = rates.sum(axis=0)
    shapes = rates.T / np.maximum(amplitudes, 1.0e-300)[:, None]
    track = paths(state["parameters"][:-2])[0][0]
    endpoint, tangent, *_ = trajectory(track, np.ones(1))

    for count, (geometry, optical) in optics.items():
        # Replace the cone with the largest overlap with the beam's direct light.
        # Also test an omitted incoming track when the resulting count is at most three.
        overlap = np.sqrt(shapes[1]) @ np.sqrt(optical.shapes[1:].T)
        closest = np.argmax(overlap)
        subsets = [tuple(j for j in range(count) if j != closest)]
        if count <= 2:
            subsets.append(tuple(range(count)))
        for subset in subsets:
            if not subset:
                continue
            retained = np.asarray(subset)
            vertices = np.vstack((endpoint[0], geometry["vertices"][retained]))
            axes = np.vstack((tangent[0], geometry["axes"][retained]))
            if not optical_sources_resolved(axes, vertices):
                continue
            extra = len(subset)
            base = len(amplitudes)
            groups = ((1,), *((base + i,) for i in range(extra)))
            yield Template(
                "beam_cones",
                np.vstack((shapes, optical.shapes[1 + retained])),
                np.column_stack((centers, optical.center[:, retained])),
                np.r_[amplitudes, optical.amplitudes[1 + retained]],
                groups,
                np.r_[np.zeros(base - 1, dtype=int), np.arange(1, 1 + extra)],
                beam.dimension + 8 * extra,
                {},
                intensity_groups=np.r_[0, np.ones(base - 1, dtype=int), np.arange(2, 2 + extra)],
            )


def pair_cones(choice, pair, optics):
    """Add the least-overlapping free cone to an energy-conserving charged pair."""
    from wcte_duet._solver.optics.model.charged_chain.chain_sources import paths
    from wcte_duet._solver.optics.reviews.finite_chains import factory
    from wcte_duet._solver.optics.reviews.light_competition import Template
    from wcte_duet._solver.optics.model.search.physical_pulse import components
    from wcte_duet._solver.optics.model.bridge_soft_mesh.source import trajectory
    from wcte_duet._solver.optics.counting import optical_sources_resolved

    model = factory(choice.event, choice.model.bg, pair["particles"], 2 * pair["order"])
    state = model(pair["parameters"], True)
    rate, centers = components(
        choice.event, model, state, separate_knockon=True, all_receivers=True
    )
    amplitudes = rate.sum(axis=0)
    shapes = rate.T / np.maximum(amplitudes[:, None], 1e-300)
    groups = tuple(tuple(1 + 2 * j for j in s) for s in pair["lineage_sections"])
    core_density = np.stack([rate[:, list(g)].sum(axis=1) for g in groups])
    core_density /= np.maximum(core_density.sum(axis=1, keepdims=True), 1e-300)
    sections = [p for p, _ in paths(pair["parameters"][:-2])]
    ends = [trajectory(sections[s[-1]], np.ones(1)) for s in pair["lineage_sections"]]
    vertices = [t[0][0] for t in ends]
    tangents = [t[1][0] for t in ends]
    n = len(shapes)
    for k, (geometry, optical) in optics.items():
        if k < 2:
            continue
        overlap = np.sqrt(core_density) @ np.sqrt(optical.shapes[1:].T)
        j = int(np.argmin(overlap.max(axis=0)))
        if not optical_sources_resolved(
            [*tangents, geometry["axes"][j]], [*vertices, geometry["vertices"][j]]
        ):
            continue
        yield Template(
            "charged_pair_plus_cone",
            np.vstack((shapes, optical.shapes[1 + j])),
            np.column_stack((centers, optical.center[:, j])),
            np.r_[amplitudes, optical.amplitudes[1 + j]],
            (*groups, (n,)),
            np.r_[np.zeros(n - 1, dtype=int), 1],
            model.dimension + 8,
            {},
            intensity_groups=np.r_[0, np.ones(n - 1, dtype=int), 2],
        )
