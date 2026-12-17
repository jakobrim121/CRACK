"""Profile an independently located stopping electron against the PMT charge and first times."""

from dataclasses import replace
from functools import lru_cache
import numpy as np
from numba import njit
from wcte_duet._solver.analytic_minimum import minimize

from ..model.detector.wctering.receiver.point_source import cap
from ..model.detector.wctering.seeding.coherent_timing import C, N_GROUP


@lru_cache(maxsize=1)
def photon_table():
    from .cascade_visible_light import material_table

    energies, cosine, photons, shifts = material_table()
    # Fit the emission centroid directly. A stopping electron's centroid
    # and clock can move independently of the interaction that emitted a gamma.
    return energies, cosine, np.ascontiguousarray(photons.mean(0).sum(axis=1))


@lru_cache(maxsize=1)
def packed_three():
    # The packed reductions match the Fir AOCL-BLAS 5.1 backend. Portable
    # installations keep their own BLAS operation; the dispatcher passes
    # the decision explicitly so disk-cached Numba code remains portable.
    from pathlib import Path

    try:
        if "libblis-mt.so.5.1.0" not in Path("/proc/self/maps").read_text():
            return False
    except OSError:
        return False
    # The numerical check also covers a dynamically switched FlexiBLAS backend.
    rng = np.random.default_rng(23701)
    vectors = rng.normal(size=(512, 2, 3))
    return bool(verify_reductions(vectors))


@njit(cache=True, inline="always")
def dot_three(a, b):
    return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1]


@njit(cache=True, inline="always")
def norm_three(a):
    return np.sqrt((a[0] * a[0] + a[1] * a[1]) + a[2] * a[2])


@njit(cache=True)
def verify_reductions(vectors):
    for a, b in vectors:
        if dot_three(a, b) != a @ b or norm_three(a) != np.linalg.norm(a):
            return False
    return True


def response(
    parameters, direction, axes, positions, normals, energies, grid, yield_table, efficiency
):
    return calibrated_response(
        parameters,
        direction,
        axes,
        positions,
        normals,
        energies,
        grid,
        yield_table,
        efficiency,
        packed_three(),
    )


@njit(cache=True)
def calibrated_response(
    parameters, direction, axes, positions, normals, energies, grid, yield_table, efficiency, packed
):
    point = parameters[:3]
    vector = direction + parameters[3] * axes[0] + parameters[4] * axes[1]
    length = np.linalg.norm(vector)
    u = vector / length
    du0 = (axes[0] - (u @ axes[0]) * u) / length
    du1 = (axes[1] - (u @ axes[1]) * u) / length
    kinetic = np.exp(parameters[5])
    j = min(len(energies) - 2, max(0, np.searchsorted(energies, kinetic) - 1))
    de = energies[j + 1] - energies[j]
    mix = (kinetic - energies[j]) / de
    spacing = grid[1] - grid[0]
    nr = len(positions)
    rate = np.zeros(nr)
    arrival = np.zeros(nr)
    jac = np.zeros((nr, 6))
    time_jac = np.zeros((nr, 3))
    delta = np.empty(3)
    ray = np.empty(3)
    inward = np.empty(3)
    for i in range(nr):
        for axis in range(3):
            delta[axis] = positions[i, axis] - point[axis]
            inward[axis] = -normals[i, axis]
        normal_range = max(abs(delta[0]), abs(delta[1]), abs(delta[2])) < 1.0e150
        distance = max(
            0.001, norm_three(delta) if packed and normal_range else np.linalg.norm(delta)
        )
        for axis in range(3):
            ray[axis] = delta[axis] / distance
        inc = dot_three(inward, ray) if packed else inward @ ray
        exposure, d_exposure = cap(inc)
        cosine = min(1.0, max(-1.0, (dot_three(u, ray) if packed else u @ ray)))
        col = min(len(grid) - 2, max(0, int((cosine - grid[0]) / spacing)))
        weight = (cosine - grid[col]) / spacing
        weak0 = yield_table[j, col]
        weak1 = yield_table[j, col + 1]
        high0 = yield_table[j + 1, col]
        high1 = yield_table[j + 1, col + 1]
        low = weak0 + weight * (weak1 - weak0)
        high = high0 + weight * (high1 - high0)
        angular = low + mix * (high - low)
        angular_slope = ((1.0 - mix) * (weak1 - weak0) + mix * (high1 - high0)) / spacing
        inv = efficiency * 1.0e-6 / (distance * distance + 0.01)
        rate[i] = inv * exposure * angular
        for axis in range(3):
            jac[i, axis] = inv * (
                angular * d_exposure * (normals[i, axis] + inc * ray[axis]) / distance
                + exposure * angular_slope * (cosine * ray[axis] - u[axis]) / distance
                + exposure * angular * (2.0 * distance / (distance * distance + 0.01)) * ray[axis]
            )
            time_jac[i, axis] = -ray[axis] * (1000.0 * N_GROUP / C)
        jac[i, 3] = inv * exposure * angular_slope * (dot_three(du0, ray) if packed else du0 @ ray)
        jac[i, 4] = inv * exposure * angular_slope * (dot_three(du1, ray) if packed else du1 @ ray)
        jac[i, 5] = inv * exposure * kinetic * (high - low) / de
        arrival[i] = distance * (1000.0 * N_GROUP / C) + parameters[6]
    return rate, arrival, jac, time_jac


def point_seeds(choice, share, old_rates, old_centers, extra):
    from ..model.search.charge_starts import weighted_quantile
    from .local_interaction import direction_chart
    from .photon_partition import photon_numbers

    m = choice.model
    pe = photon_numbers(m.q)
    weights = share * pe
    points = m.pos * 0.001
    if weights.sum() < 5.0:
        return []
    centroid = np.average(points[m.ix], axis=0, weights=weights)
    starts = [np.asarray(p) for p in extra]
    starts.extend([centroid * 0.80, centroid * 0.40, np.zeros(3)])
    unique = []
    for point in starts:
        if not np.all(np.isfinite(point)) or any(
            np.linalg.norm(point - other) < 0.12 for other in unique
        ):
            continue
        unique.append(point)
    if not unique:
        return []
    es, cosine, table = photon_table()
    comp = choice.selection
    from ..model.search.fixed_prefix_time_score import value_for_prefix

    score = value_for_prefix(comp, old_rates, old_centers)
    out = []
    for point in unique:
        delta = points[m.ix] - point
        dist = np.maximum(np.linalg.norm(delta, axis=1), 0.001)
        rays = delta / dist[:, None]
        axis = weights @ rays
        if np.linalg.norm(axis) < 1.0e-5:
            continue
        axis = axis / np.linalg.norm(axis)
        # Isolated single-PE times are unbiased. Shift multi-PE times to their
        # expected common emission clock before the exact first-pulse fit.
        clock = weighted_quantile(comp.time - 1000.0 * N_GROUP / C * dist, weights, [0.50])[0]
        chart = direction_chart(axis)
        x = np.r_[point, 0.0, 0.0, np.log(7.0), clock, 0.0, 0.0]
        rates, t, j, dt = response(x, axis, chart, points, m.normals, es, cosine, table, m.response)
        est = np.clip(7.0 * weights.sum() / max(rates.sum(), 1.0e-10), 1.01, 30.0)
        x[5] = np.log(est)
        rate, t, *_ = response(x, axis, chart, points, m.normals, es, cosine, table, m.response)
        sums = old_rates.sum(1) + rate
        q = m.obs.score(sums, m.ix)[0]
        logp = score(rate[:, None], t[:, None]).sum()
        out.append((0.65 * q + 0.35 * logp, x, axis, chart))
    return sorted(out, key=lambda o: -o[0])


def fit_spot(choice, old, share, extra, *, maximum, start=None, minimum=1.001, spectrum=None):
    from ..model.search.selected_pulse import score_for_centers
    from ..model.detector.wctering.likelihood.geometry import NORMALS, UPPER

    template = old["_template"]
    m = choice.model
    base = old["_rates"]
    times = template.center + np.asarray(old["clocks"])[template.time_groups]
    likelihood = score_for_centers(choice.selection, times)
    points = np.ascontiguousarray(m.pos * 0.001)
    if start is None:
        seeds = point_seeds(choice, share, base, times, extra)
        if not seeds:
            return None
        _, x, axis, frame = seeds[0]
    else:
        from .local_interaction import direction_chart

        axis = start["axis"]
        frame = direction_chart(axis)
        x = np.r_[start["position"], 0.0, 0.0, np.log(start["energy"]), start["clock"], 0.0, 0.0]
    grid = photon_table() if spectrum is None else spectrum
    bound = (
        [(-1.9, 1.9)] * 3
        + [(-2.0, 2.0)] * 2
        + [
            (np.log(minimum), np.log(maximum)),
            (choice.selection.gate[0] - 22.0, choice.selection.gate[1] + 2.0),
            (-4.0, 2.0),
            (-1.2, 0.8),
        ]
    )
    x[5] = np.clip(x[5], *bound[5])

    def evaluate(theta, report=False):
        rate, t, jac, dt = response(theta, axis, frame, points, m.normals, *grid, m.response)
        amplitudes = base * np.r_[np.exp(theta[7]), np.full(base.shape[1] - 1, np.exp(theta[8]))]
        rates = np.column_stack([amplitudes, rate])
        joint, dr, dc = likelihood(rates, np.column_stack([times, t]))
        q, g = m.obs.score(rates.sum(axis=1), m.ix)
        derivative = 0.35 * dr - 0.65 * g[:, None]
        tc = 0.35 * dc[:, -1]
        grad = np.r_[
            derivative[:, -1] @ jac,
            tc.sum(),
            derivative[:, 0] @ amplitudes[:, 0],
            np.sum(derivative[:, 1:-1] * amplitudes[:, 1:]),
        ]
        grad[:3] += tc @ dt
        # Emission centre is contained in instrument water. A soft barrier
        # permits derivatives through optimization steps beyond the wall.
        violation = np.maximum(NORMALS @ theta[:3] - UPPER + 0.003, 0.0)
        score = 0.35 * joint.sum() + 0.65 * q - 2.0e5 * (violation @ violation)
        grad[:3] -= 4.0e5 * violation @ NORMALS
        if report:
            return score, rate, t, violation.max()
        return -score / m.total, -grad / m.total

    opt = minimize(
        evaluate,
        x,
        method="L-BFGS-B",
        jac=True,
        bounds=bound,
        options=dict(maxiter=38, ftol=1.0e-9, gtol=8.0e-6, maxls=14),
    )
    score, rate, center, violation = evaluate(opt.x, True)
    if not np.isfinite(score) or violation > 0.006 or rate.sum() < 2.0:
        return None
    fitted_axis = axis + opt.x[3:5] @ frame
    return dict(
        score=score,
        rate=rate,
        arrival=center - opt.x[6],
        clock=opt.x[6],
        energy=np.exp(opt.x[5]),
        position=opt.x[:3],
        axis=fitted_axis / np.linalg.norm(fitted_axis),
        old_amplitudes=np.r_[np.exp(opt.x[7]), np.full(base.shape[1] - 1, np.exp(opt.x[8]))]
        * base.sum(0),
    )


def attach(choice, old, spot):
    from .threshold_light import fit_replacement

    t = old["_template"]
    strength = spot["rate"].sum()
    groups = t.intensity_groups
    j = len(t.amplitudes)
    newgroup = int(groups.max()) + 1
    limits = dict(t.limits)
    # The energy was profiled inside the allowed interval. Hold the light
    # yield from that transport calculation fixed in the final joint clock fit.
    limits[newgroup] = (strength, strength)
    core = t.core_groups or ((j,),)
    rival = replace(
        t,
        label="conversion_" + old["label"],
        shapes=np.vstack([t.shapes, spot["rate"] / strength]),
        center=np.column_stack([t.center, spot["arrival"]]),
        amplitudes=np.r_[spot["old_amplitudes"], strength],
        time_groups=np.r_[t.time_groups, len(old["clocks"])].astype(int),
        intensity_groups=np.r_[groups, newgroup].astype(int),
        dimensions=t.dimensions + 6,
        limits=limits,
        core_groups=core,
    )
    out = fit_replacement(choice, rival, old.get("_kept", t.core_groups))
    if out is None or any(h["gate_pmt_support"] < choice.minimum for h in out["neighborhoods"]):
        return None
    if "_transport" in old:
        out["_transport"] = old["_transport"]
        out["_hard_dimension"] = old.get("_hard_dimension", 7 * len(old["_transport"][0]) + 3)
    if "_localized_recoil" in old:
        out["_localized_recoil"] = old["_localized_recoil"]
    out["_electron_paths"] = list(old.get("_electron_paths", ()))
    out.update(
        conversion_energy=float(spot["energy"]),
        conversion_vertex=spot["position"].tolist(),
        _conversion_spot=spot,
        _conversion_base=old,
        scattering_cost=old.get("scattering_cost", 0.0),
    )
    return out


def compare(choice, trials, optics):
    from .light_competition import Template
    from ..model.bridge_soft_mesh.material import material
    from .photon_partition import photon_numbers

    m = choice.model
    minimum = choice.minimum
    edge = material("electron")["energy_at"](material("electron")["margin_mm"])
    zero = trials[0]
    if "_template" not in zero:
        rate = zero["amplitude"] * m.bg
        zero["_rates"] = rate[:, None]
        zero["_template"] = Template(
            "diffuse",
            m.bg[None, :],
            np.empty((len(m.active), 0)),
            np.array([rate.sum()]),
            (),
            np.zeros(0, dtype=int),
            1,
            {},
            np.array([0]),
        )

    def score(r):
        return (
            2.0
            * np.sum(
                0.65 * np.asarray(r["charge_by_module"]) + 0.35 * np.asarray(r["joint_by_module"])
            )
            - (r["dimension"] + len(r["clocks"])) * np.log(max(2, len(m.ix)))
            - r.get("scattering_cost", 0.0)
        )

    levels = {}
    for r in trials:
        if "_rates" not in r:
            continue
        k = r["count"]
        if k not in levels or score(r) > score(levels[k]):
            levels[k] = r
    rivals = []
    pe = photon_numbers(m.q)
    for k, lower in sorted(levels.items()):
        if k == 0 and len(m.ix) > 9 * minimum:
            continue
        for iteration in range(2):
            background = lower["fractions"]["prompt"][:, 0]
            unexplained = background.copy()
            if iteration:
                # A previously fitted uncounted conversion is already present in the rate field.
                assigned = lower["_rates"][m.ix, -1] / np.maximum(
                    1.0e-12, lower["_rates"][m.ix].sum(1)
                )
                unexplained = np.maximum(0.0, unexplained - assigned)
            weights = unexplained * pe
            if weights.sum() < minimum:
                break
            proposals = []
            if k + 1 in levels:
                upper = levels[k + 1]
                extras = upper["fractions"]["prompt"][:, 1:]
                overlap = (pe * unexplained) @ extras
                if overlap.size and max(overlap) > minimum:
                    col = extras[:, int(np.argmax(overlap))]
                    proposals.append(unexplained * col)
            proposals.append(unexplained)
            candidate = None
            for share in proposals[:1]:
                if share @ pe < minimum:
                    share = unexplained
                geom = []
                if k + 1 in optics:
                    g = optics[k + 1][0]
                    for p in g["vertices"]:
                        geom.append(0.001 * np.asarray(p))
                spot = fit_spot(choice, lower, share, geom, maximum=edge * (1.0 - 1.0e-6))
                if spot is not None:
                    candidate = attach(choice, lower, spot)
            if candidate is None:
                break
            rivals.append(candidate)
            if score(candidate) <= score(lower):
                break
            lower = candidate
    return rivals
