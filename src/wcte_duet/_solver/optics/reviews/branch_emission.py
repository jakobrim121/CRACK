"""Fit a second outgoing charged particle from a common, optically reconstructed interaction."""

from dataclasses import replace
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from numba import njit

from .local_interaction import direction_chart
from .simultaneous_turns import point
from ..counting import track_counting


@lru_cache(maxsize=1)
def directions():
    # Equal-solid-angle grid, supplemented below by the directions measured in this event.
    n = 336
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


@njit(cache=True)
def scan(rays, exposure, slope, information, axes, cosines):
    # A Hough projection of the efficient score for adding a short charged interval.
    # Cosine-space binning avoids evaluating a dense angular Gaussian at each trial.
    n = len(cosines)
    res = np.zeros((len(axes), n))
    amp = np.zeros_like(res)
    grid = np.arange(121) / 60.0 - 1.0
    shape = np.empty((n, 121))
    for c in range(n):
        opening = np.arccos(cosines[c])
        for b in range(121):
            angle = np.arccos(grid[b])
            shape[c, b] = np.exp(-0.5 * ((angle - opening) / 0.095) ** 2)
    shape2 = shape * shape
    first = slope * exposure
    second = information * (exposure**2)
    for a in range(len(axes)):
        g = np.zeros(121)
        h = np.zeros(121)
        for j in range(len(rays)):
            c = rays[j, 0] * axes[a, 0] + rays[j, 1] * axes[a, 1] + rays[j, 2] * axes[a, 2]
            b = min(120, max(0, int((c + 1.0) * 60 + 0.5)))
            g[b] += first[j]
            h[b] += second[j]
        for c in range(n):
            col = shape[c]
            grad = g @ col
            fisher = h @ shape2[c]
            if grad > 0 and fisher > 1.0e-12:
                amp[a, c] = grad / fisher
                res[a, c] = grad / np.sqrt(fisher)
    return res, amp


def activated_states(trial):
    from ..model.charged_chain.chain_sources import paths
    from ..model.bridge_soft_mesh.material import material
    from ..model.search.physical_pulse import flight_integral
    from ..model.bridge_soft_mesh.source import trajectory
    from ..model.detector.wctering.seeding.coherent_timing import C

    parts, x = trial["_transport"]
    arcs = [p for p, _ in paths(np.asarray(x)[:-2])]
    clock = 0.0
    for i, (p, species) in enumerate(zip(arcs, parts)):
        water = material(species)
        start, stop = 1000.0 * p[9], 1000.0 * p[9] * (1.0 - p[10])
        primitive = flight_integral(species)
        clock += float(primitive(start) - primitive(max(0.0, stop))) / C
        v, u, *_ = trajectory(p, np.ones(1))
        e = water["mass"] + float(water["energy_at"](max(0.0, stop)))
        momentum = np.sqrt(max(0.0, e**2 - water["mass"] ** 2)) * u[0]
        baryons = int(species == "proton")
        axes = [u[0]]
        if i + 1 < len(parts):
            sibling = parts[i + 1]
            child = arcs[i + 1]
            w = material(sibling)
            out = w["mass"] + float(w["energy_at"](1000.0 * child[9]))
            momentum = momentum - np.sqrt(max(0.0, out**2 - w["mass"] ** 2)) * child[3:6]
            e -= out
            baryons -= int(sibling == "proton")
            axes.append(child[3:6])
        yield v[0] * 0.001, clock, e, momentum, baryons, axes


def mass_budget(baryons):
    from ..model.bridge_soft_mesh.conservation import ISOBARS, U, ELECTRON, TARGETS

    # The lightest stable A=14 isobar is needed when two protons leave oxygen.
    masses = {**ISOBARS, 14: (14.00307400443, 7)}
    return [
        (masses[a][0] * U, max(0.0, masses[a + baryons][0] * U - masses[a + baryons][1] * ELECTRON))
        for a in TARGETS
        if a + baryons in masses
    ]


def surplus(vertex, particle, ran, axis):
    from ..model.bridge_soft_mesh.material import material

    _, _, available, rest, baryons, _ = vertex
    water = material(particle)
    E = water["mass"] + float(water["energy_at"](1000.0 * ran))
    momentum = np.sqrt(max(0.0, E**2 - water["mass"] ** 2))
    missing = np.linalg.norm(rest - momentum * axis)
    return max(
        available + target - E - np.hypot(mass, missing) + 0.02
        for target, mass in mass_budget(baryons - int(particle == "proton"))
    )


def seeds(
    choice, trial, optics, *, movable=False, particles=("pion", "proton", "electron"), mode_limit=6
):
    from ..model.search.charge_starts import allowed_chord
    from ..model.bridge_soft_mesh.material import material
    from ..model.search.timed_charged_light import projected_aperture
    from .value_only_receiver import receiver_values
    from ..model.detector.wctering.seeding.coherent_timing import C, N_GROUP

    m = choice.model
    t = trial["_template"]
    rates = trial["_rates"]
    time = t.center + np.asarray(trial["clocks"])[t.time_groups]
    mu = rates.sum(1)
    eff = np.exp(trial["_transport"][1][-2])
    from ..model.search.infinitesimal_source import probe

    slope_for_clock = probe(choice.selection, rates, time)
    _, neg = m.obs.score(mu, m.ix)
    q_info = (1.0 - m.obs.r) / (1.0 + 1.0 / m.obs.shape) / np.maximum(mu, 0.045)
    axis = np.vstack([directions(), *[np.asarray(g["axes"]) for g, _ in optics.values()]])
    angles = np.radians([11.0, 19.0, 26.0, 32.5, 38.0, 41.5])
    init = []
    relaxed = []
    for site, vertex in enumerate(activated_states(trial)):
        if movable:
            parts, obs_x = trial["_transport"]
            alternative = np.asarray(obs_x).copy()
            j = 9 + 9 * site
            larger = min(3.0 * alternative[j], 0.000999 * material(parts[site])["maximum_range_mm"])
            alternative[j + 1] *= alternative[j] / larger
            alternative[j] = larger
            lifted = list(activated_states({"_transport": (parts, alternative)}))[site]
        origin, clock, _, _, _, tangents = vertex
        dr = m.pos * 0.001 - origin
        d = np.maximum(np.linalg.norm(dr, axis=1), 1.0e-6)
        ray = dr / d[:, None]
        arrival = clock + trial["clocks"][0] + 1000.0 * N_GROUP / C * d
        der = slope_for_clock(arrival)
        gradient = np.clip(0.35 * der - 0.65 * neg, -1.0, 12.0)
        exposure = projected_aperture((-np.einsum("ij,ij->i", m.normals, ray))[:, None])[:, 0] / (
            d * d + 0.01
        )
        score, amp = scan(ray, exposure, gradient, q_info, axis, np.cos(angles))
        # Continuing a collinear parent belongs to its existing ring.
        allowed = np.all(axis @ np.asarray(tangents).T < track_counting.get().merge_cosine, axis=1)
        score[~allowed] = -np.inf
        modes = []
        for j in np.argsort(score.ravel())[::-1]:
            a, b = np.unravel_index(j, score.shape)
            if score[a, b] <= 0.0:
                break
            u = axis[a]
            if any(u @ v > 0.970 and abs(angles[b] - op) < 0.13 for v, op in modes):
                continue
            modes.append((u, angles[b]))
            if len(modes) == mode_limit:
                break
        for u, opening in modes:
            chord = allowed_chord(origin, u)
            if chord is None or chord[0] > 0.001 or chord[1] < 0.014:
                continue
            for species in particles:
                w = material(species)
                beta = min(0.999, 1.0 / (w["index"] * np.cos(opening)))
                energy = w["mass"] * (1.0 / np.sqrt(1.0 - beta**2) - 1.0)
                threshold = float(w["energy_at"](w["margin_mm"]))
                if species == "electron":
                    energies = [threshold * 0.73, threshold * 1.5]
                else:
                    energies = [
                        max(w["energy"][0] + 1.0, energy),
                        max(threshold + 9.0, energy * 1.15),
                    ]
                for E in energies:
                    r = float(w["range_at"](E)) * 0.001
                    if not np.isfinite(r):
                        continue
                    direct = surplus(vertex, species, r, u) >= 0.0
                    if not direct and (not movable or surplus(lifted, species, r, u) < 0.0):
                        continue
                    width = float(np.clip(trial["_transport"][1][11], np.log(0.025), np.log(0.14)))
                    for length in (0.060, 0.22):
                        length = min(length, 0.995 * r, 0.994 * chord[1])
                        if length < 0.006:
                            continue
                        p = np.r_[origin, u, np.zeros(3), r, length / r, width]
                        raw = (
                            1000.0
                            * length
                            * eff
                            * receiver_values(m.pos, m.normals, p, 3, species).sum(0)
                        )
                        # An exact charge score follows the broad angular scan.
                        ll = m.obs.score(mu + raw, m.ix)[0]
                        (init if direct else relaxed).append((ll, vertex, species, p))

    def shortlist(records):
        best = []
        for entry in sorted(records, key=lambda s: -s[0]):
            _, v, sp, p = entry
            if any(
                sp == other[2]
                and np.linalg.norm(v[0] - other[1][0]) < 0.015
                and p[3:6] @ other[3][3:6] > 0.958
                for other in best
            ):
                continue
            best.append(entry)
            if len(best) >= 3:
                break
        return best

    return (shortlist(init), shortlist([*init, *relaxed])) if movable else shortlist(init)


def fit_branch(choice, trial, vertex, species, p):
    from ..model.bridge_soft_mesh.geometry import hardware_margin
    from ..model.bridge_soft_mesh.material import material
    from ..model.search.physical_pulse import wavefront
    from ..model.bridge_soft_mesh.source import raw

    m = choice.model
    t = trial["_template"]
    eff = np.exp(trial["_transport"][1][-2])
    base = trial["_rates"]

    water = material(species)
    u = p[3:6].copy()
    axes = direction_chart(u)
    start = np.r_[0.0, 0.0, np.log(p[9:11]), p[11], 0.0, 0.0]
    bounds = [(-1.0, 1.0)] * 2 + [
        (
            np.log(max(0.003, water["range_at"](water["energy"][0] + 0.2) * 0.001)),
            np.log(0.9999 * water["maximum_range_mm"] * 0.001),
        ),
        (np.log(0.002), 0.0),
        tuple(m.bounds[11]),
        (-1.3, 0.5),
        (-2.5, 0.7),
    ]

    def unpack(z):
        path = p.copy()
        v = u + z[:2] @ axes
        n = np.linalg.norm(v)
        a = v / n
        path[3:6] = a
        path[9:11] = np.exp(z[2:4])
        path[11] = z[4]
        return path, (axes - (axes @ a)[:, None] * a) / n

    def evaluate(z, order=6, ret=False):
        path, D = unpack(z)
        vals, jac = raw(m.pos, m.normals, path, order, False, species)
        length = path[9] * path[10] * 1000.0
        lines = vals * length * eff
        signal = lines.sum(0)
        primary = base[:, 1:].sum(1) * np.exp(z[5])
        sky = base[:, 0] * np.exp(z[6])
        ll, ng = m.obs.score(signal + primary + sky, m.ix)
        if ret:
            return ll, lines, primary, sky
        along = jac.sum(0)
        der = length * eff * (ng @ along)
        share = ng @ signal
        g = np.r_[
            D @ der[3:6],
            path[9] * der[9] + share,
            path[10] * der[10] + share,
            der[11],
            ng @ primary,
            ng @ sky,
        ]
        return -ll / m.total, g / m.total

    def limits(z):
        path, _ = unpack(z)
        from ..model.detector.wctering.likelihood.geometry import NORMALS, UPPER

        end = path[:3] + path[3:6] * (path[9] * path[10])
        return np.r_[
            UPPER - NORMALS @ end,
            surplus(vertex, species, path[9], path[3:6]) * 0.001,
            track_counting.get().merge_cosine - np.asarray(vertex[-1]) @ path[3:6],
        ]

    opt = minimize(
        evaluate,
        start,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=[dict(type="ineq", fun=limits)],
        options=dict(maxiter=24, ftol=3.0e-7),
    )
    z = opt.x if min(limits(opt.x)) >= -1.0e-7 and opt.fun <= evaluate(start)[0] else start
    if min(limits(z)) < -1.0e-7 or hardware_margin(unpack(z)[0]) < 1.0e-6:
        return None
    ll, lines, *_ = evaluate(z, 16, True)
    ll2, lines2, *_ = evaluate(z, 32, True)
    if abs(ll - ll2) > 0.06:
        return None
    path, _ = unpack(z)
    centers = wavefront(m.pos, m.normals, path, species, order=6)[0] + vertex[1]
    # The common vertex fixes the new section's clock. Its absolute yield is
    # tied to the calibrated response of the charged parent.
    lines = lines2
    mass = lines.sum(1)
    if mass.sum() < 1.0:
        return None
    strength = (
        trial["ring_amplitudes"] * np.r_[np.exp(z[6]), np.full(base.shape[1] - 1, np.exp(z[5]))]
    )
    # Geometric fits have already fixed the parent's physical absolute scale.
    # Allow the common profiled gain to move all charged sections together.
    index = len(strength)
    ag = t.intensity_groups.copy()
    ag = np.r_[ag, ag[1], ag[1]]
    candidate = replace(
        t,
        label="branch_" + species + "_" + trial["label"],
        shapes=np.vstack([t.shapes, lines / np.maximum(mass[:, None], 1.0e-300)]),
        center=np.column_stack([t.center, centers.T]),
        amplitudes=np.r_[strength, mass],
        time_groups=np.r_[t.time_groups, 0, 0],
        core_groups=(*trial.get("_kept", t.core_groups), (index,)),
        intensity_groups=ag,
        dimensions=t.dimensions + 5,
    )
    out = choice.fit(candidate, iterations=22)
    if out is None:
        return None
    keep = [
        i for i, v in enumerate(out["neighborhoods"]) if v["gate_pmt_support"] >= choice.minimum
    ]
    out["_kept"] = tuple(candidate.core_groups[i] for i in keep)
    out["count"] = len(keep)
    out["neighborhoods"] = [out["neighborhoods"][i] for i in keep]
    for name, f in out["fractions"].items():
        s = f[:, 1 + np.array(keep, int)]
        out["fractions"][name] = np.column_stack([1.0 - s.sum(1), s])
    out.update(
        _base_sections=len(trial["_transport"][0]),
        branch_particle=species,
        branch_kinetic_mev=float(water["energy_at"](1000.0 * path[9])),
        branch_path=path,
        scattering_cost=trial.get("scattering_cost", 0.0),
    )
    out["_retained_branch"] = index, species, path
    return out


def compare(choice, trials, optics):
    from .simultaneous_turns import nuisance

    best = {}
    for t in trials:
        if "_transport" not in t or t["count"] not in (1, 2, 3) or len(t["_transport"][0]) > 3:
            continue
        if nuisance(t) is None:
            continue
        k = t["count"]
        s = point(t, choice.event)
        if k not in best or s > best[k][0]:
            best[k] = (s, t)
    result = []
    for _, t in best.values():
        fixed, free = seeds(choice, t, optics, movable=True)
        for _, v, species, seed in fixed[:2]:
            candidate = fit_branch(choice, t, v, species, seed)
            if candidate is not None:
                result.append(candidate)
        if t["count"] <= 2:
            from .movable_reaction import optimize

            for _, v, species, seed in free[:1]:
                candidate = optimize(choice, t, v, species, seed)
                if candidate is not None:
                    result.append(candidate)
    return result
