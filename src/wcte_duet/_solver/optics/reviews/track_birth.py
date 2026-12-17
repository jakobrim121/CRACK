"""Profile an additional finite emitter against all measured light in the current event."""

import numpy as np

from .simultaneous_turns import point


def nuisance_space(model, row, mean):
    """Remove changes in charge that the freely varying nuisance yields can already explain."""
    field = row["_rates"]
    template = row["_template"]
    labels = template.intensity_groups
    if labels is None:
        labels = np.arange(field.shape[1])
    soft = []
    for g in np.unique(labels):
        limits = template.limits.get(g, (0.0, np.inf))
        low, high = (0.0, limits) if np.isscalar(limits) else limits
        if high <= low:
            continue
        power = field[:, labels == g].sum(1)
        total = power.sum()
        if total > 0.0:
            soft.append(power / total)
    weight = (1.0 - model.obs.r) / (1.0 + 1.0 / model.obs.shape) / np.maximum(mean, 1.0e-8)
    if not soft:
        return weight, np.empty((0, len(mean)))
    mat = np.asarray(soft) * np.sqrt(weight)
    _, sigma, right = np.linalg.svd(mat, full_matrices=False)
    return weight, right[sigma > max(mat.shape) * np.finfo(float).eps * sigma[0]]


def path_modes(choice, records, lead, particle):
    from .replace_prompt_pulse import direct_paths
    from ..track_models.staged_physics.primary import Aperture
    from ..model.bridge_soft_mesh.material import material
    from .value_only_receiver import receiver_values

    model = choice.model
    input_seen = set()
    modes = []
    for r in records:
        if "_template" not in r:
            continue
        f = r["_rates"]
        t = r["_template"]
        clocks = np.asarray(r["clocks"])
        for c, (sp, p) in {**r.get("_wall_direct_geometry", {}), **direct_paths(r)}.items():
            if sp not in ("pion", "proton", "electron") or not 0 < c < f.shape[1]:
                continue
            key = sp, p.tobytes()
            if key in input_seen:
                continue
            input_seen.add(key)
            light = f[:, c]
            amount = light.sum()
            if amount <= 0.0:
                continue
            modes.append((sp, p, light, t.center[:, c - 1], float(clocks[t.time_groups[c - 1]])))
    # A beam hypothesis has a measured port but an unknown energy and length.
    # Integrate physical starts at Cherenkov openings spanning threshold to saturation.
    port = Aperture()
    w = material(particle)
    axis = np.array([0.0, 0.0, 1.0])
    origin = np.array([0.0, 0.0, port.z + 0.0005])
    for angle in np.radians([15.0, 24.0, 31.0, 36.0, 39.0, 41.0]):
        b = 1.0 / (w["index"] * np.cos(angle))
        if b >= 1.0:
            continue
        kinetic = w["mass"] * (1.0 / np.sqrt(1.0 - b * b) - 1.0)
        if kinetic > w["energy"][-1]:
            continue
        ran = 0.001 * float(w["range_at"](kinetic))
        for length in (0.035, 0.10, 0.25, 0.65):
            if length > ran or length > 2.0:
                continue
            p = np.r_[origin, axis, np.zeros(3), ran, length / ran, np.log(0.045)]
            light = (
                model.response
                * 1000.0
                * length
                * receiver_values(model.pos, model.normals, p, 4, particle).sum(0)
            )
            if light.sum() > 0.0:
                modes.append((particle, p, light, None, None))
    return modes


def compare(choice, records, particle):
    from .finite_daughter import geometry_fit
    from .indirect_light import extend
    from .observable_electron_turns import partition
    from .photon_partition import photon_numbers
    from ..model.search.physical_pulse import wavefront
    from .receiver_dispersion import rescore
    from .residual_charged_track import trial_seed

    if not records:
        return []
    leader = max(records, key=lambda r: point(r, choice.event))
    if "_template" not in leader:
        return []
    direct = leader.get("_unreflected_parent", leader)
    model = choice.model
    photons = photon_numbers(model.q)
    free = np.clip(leader["fractions"]["prompt"][:, 0], 0.0, 1.0)
    if free @ photons < choice.minimum:
        return []
    field = leader["_rates"]
    mean = field.sum(1)
    _, ng = model.obs.score(mean, model.ix)
    weight, span = nuisance_space(model, leader, mean)
    root = np.sqrt(weight)
    # This is the efficient likelihood score with nuisance yields projected out.
    # The observed geometry may put a source inside an already bright soft site.
    ranked = []
    for sp, p, light, clocked, clock in path_modes(choice, records, leader, particle):
        total = light.sum()
        shape = light / total
        metric = root * shape
        if len(span):
            metric = metric - (span @ metric) @ span
        curvature = metric @ metric
        if curvature <= 1.0e-15:
            continue
        slope = -(ng / root) @ metric
        if slope <= 0.0:
            continue
        amp = min(slope / curvature, model.total)
        score = slope * amp - 0.5 * curvature * amp**2
        share = amp * shape[model.ix] / np.maximum(1.0e-15, mean[model.ix] + amp * shape[model.ix])
        support = -np.expm1(photons * np.log1p(-np.clip(share, 0.0, 1.0 - 1.0e-15)))
        if support.sum() < choice.minimum:
            continue
        ranked.append((score, sp, p, shape, amp, clocked, clock))
    tested = []
    visited = []
    for _, sp, p, shape, amp, flight, clock in sorted(ranked, key=lambda x: -x[0]):
        # Nearby hypotheses with the same mass and receiver illumination give
        # the same local start. Retain distinct directions and illumination.
        if any(a == sp and np.sqrt(shape * f).sum() > 0.96 for a, f in visited):
            continue
        visited.append((sp, shape))
        if flight is None:
            flight = wavefront(model.pos, model.normals, p, sp, order=6)[0][0]
        mode = (0.0, {}, shape, amp, flight)
        proposal = trial_seed(choice, direct, mode, initial_clock=clock)
        if proposal is not None:
            ready, c, _ = proposal
            fit = geometry_fit(
                choice, ready, c, sp, p, bool(p[10] >= 1.0 - 1.0e-5), keep_clocks=True
            )
            if fit is not None:
                if leader is not direct:
                    fit = extend(choice, fit)
                if fit is not None:
                    fit["label"] = "conditional_track_birth_" + fit["label"]
                    tested.append(fit)
        if len(visited) >= 4:
            break
    if not tested:
        return []
    best = max(rescore(choice, tested), key=lambda x: point(x, choice.event))
    return [partition(choice, best)]
