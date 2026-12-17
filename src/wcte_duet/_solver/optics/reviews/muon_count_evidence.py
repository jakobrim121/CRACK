"""Check that a second beam-muon ring predicts independent detector light."""

from dataclasses import replace

import numpy as np


def is_muon(candidate):
    transport = candidate.get("_transport")
    return transport is not None and all(particle == "muon" for particle in transport[0])


def has_resolved_track_turn(candidate):
    """The counted groups must trace one geometrically joined muon."""
    from .replace_prompt_pulse import direct_paths
    from ..model.bridge_soft_mesh.source import trajectory
    from ..counting import track_counting

    geometry = {**direct_paths(candidate), **candidate.get("_wall_direct_geometry", {})}
    groups = candidate.get("_kept", candidate["_template"].core_groups)
    paths = [
        [
            geometry[column][1]
            for column in group
            if column in geometry and geometry[column][0] == "muon"
        ]
        for group in groups
    ]
    links = [set() for _ in paths]
    for i, before_group in enumerate(paths):
        for before in before_group:
            ending, tangent, _, _ = trajectory(before, np.ones(1))
            for j, after_group in enumerate(paths):
                if j == i:
                    continue
                if any(
                    np.linalg.norm(ending[0] - 1000.0 * after[:3]) <= 1.0e-3
                    and tangent[0] @ after[3:6] < track_counting.get().merge_cosine
                    for after in after_group
                ):
                    links[i].add(j)
                    links[j].add(i)
    visited, pending = {0}, [0]
    while pending:
        neighbors = links[pending.pop()] - visited
        pending.extend(neighbors)
        visited.update(neighbors)
    return len(visited) == len(groups)


def independent_light(choice, before, after):
    """Test each new group against the PE left unexplained by the control."""
    ref = before["fractions"]["prompt"]
    fit = after["fractions"]["prompt"]
    capped = np.minimum(choice.model.q, 2.0)
    original = capped @ ref[:, 1]
    overlap = capped @ np.minimum(ref[:, 1, None], fit[:, 1:])
    denominator = original + capped @ fit[:, 1:]
    incumbent = int(np.argmax(2.0 * overlap / np.maximum(denominator, 1.0e-30)))
    if overlap[incumbent] < 0.75 * original:
        return False
    fresh = np.minimum(fit[:, 1:], np.maximum(0.0, ref[:, 0] - fit[:, 0])[:, None])
    return all(
        len(np.unique(choice.event.pmt_ids[share >= 0.5])) >= choice.minimum
        for j, share in enumerate(fresh.T)
        if j != incumbent
    )


def forecast(choice, before, after, folds, likelihood):
    """Reprofile charge and clocks on two detector folds and score the third."""
    measured = []
    original = choice.receiver_weights
    templates = [
        replace(row["_template"], amplitudes=row["_rates"].sum(0)) for row in (before, after)
    ]
    try:
        for fold in np.unique(folds):
            held = folds == fold
            choice.receiver_weights = (~held).astype(float)
            control, rival = (
                choice.fit(template, initial_clocks=row["clocks"], iterations=24)
                for template, row in zip(templates, (before, after), strict=True)
            )
            if control is None or rival is None:
                return None
            difference = (likelihood(rival)[held] - likelihood(control)[held]).sum(0)
            measured.append(float(2.0 * difference @ [1.0, choice.time_weight]))
    finally:
        choice.receiver_weights = original
    return measured


def compare(choice, candidates):
    """Keep the resolved count only when it survives the single-muon control."""
    from .receiver_geometry_holdout import ReceiverLikelihood, receiver_folds
    from .simultaneous_turns import point

    primary = max(
        (row for row in candidates if row["count"] == 1 and is_muon(row)),
        key=lambda row: point(row, choice.event),
        default=None,
    )
    if primary is None:
        return candidates
    base = point(primary, choice.event)
    choices = [row for row in candidates if row["count"] <= 1]
    current = max(point(row, choice.event) for row in choices)
    contenders = sorted(
        (row for row in candidates if row["count"] > 1 and point(row, choice.event) > current),
        key=lambda row: -point(row, choice.event),
    )
    if not contenders:
        return candidates
    folds = receiver_folds(choice.model.active, choice.model.pos)
    likelihood = ReceiverLikelihood(choice)
    for rival in contenders:
        if "_template" not in rival:
            continue
        if independent_light(choice, primary, rival):
            return choices + [rival]
        # When the extra group redistributes light already explained by the
        # primary, require a physical change of direction on that trajectory.
        # Independent secondary light is covered by the preceding test.
        if not has_resolved_track_turn(rival):
            continue
        predicted = forecast(choice, primary, rival, folds, likelihood)
        if predicted is None:
            continue
        degrees = max(
            1,
            rival["dimension"]
            + len(rival["clocks"])
            - primary["dimension"]
            - len(primary["clocks"]),
        )
        penalty = degrees * np.log(max(2, len(choice.model.q)))
        if min(predicted) > 0.0 and sum(predicted) > penalty:
            report = dict(
                fold_deviance=predicted,
                penalty=float(penalty),
                gain=float(point(rival, choice.event) - base),
            )
            return choices + [dict(rival, muon_count_evidence=report)]
    return choices
