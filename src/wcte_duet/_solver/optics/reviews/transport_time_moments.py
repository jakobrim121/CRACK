"""Differentiate the photon-weighted arrival time of a finite charged arc."""

from functools import lru_cache
import math

from numba import njit
import numpy as np

from ..model.bridge_soft_mesh import source
from ..model.bridge_soft_mesh.material import material
from ..model.search.physical_pulse import flight_integral
from ..model.detector.wctering.receiver.point_source import cap
from ..model.detector.wctering.seeding.coherent_timing import C, N_GROUP


DELAY_PER_MM = N_GROUP / C


@njit(cache=True)
def moments(positions, normals, x, u, weights, path, emission, flight, flight_jacobian):
    points, axes, dp, da = path
    rates = np.zeros(len(positions))
    time_mass = np.zeros_like(rates)
    grad_rate = np.zeros((len(positions), 12))
    grad_time_mass = np.zeros_like(grad_rate)
    width2 = math.exp(2.0 * x[11])
    for j, node in enumerate(u):
        theta, strength, energy_response, energy_angle, norm_angle, norm_width, variance, vr, vf = (
            emission[j]
        )
        if strength <= 0.0:
            continue
        low = math.cos(min(math.pi, theta + 12.0 * math.sqrt(variance)))
        high = math.cos(max(0.0, theta - 12.0 * math.sqrt(variance)))
        for i, receiver in enumerate(positions):
            delta = receiver - points[j]
            distance = max(math.sqrt(delta @ delta), 1.0e-9)
            ray = delta / distance
            raw_cos = ray @ axes[j]
            if raw_cos < low or raw_cos > high:
                continue
            cosine = min(max(raw_cos, -1.0 + 1.0e-10), 1.0 - 1.0e-10)
            incidence = normals[i] @ ray
            accept, d_accept = cap(-incidence)
            denominator = distance * distance + 10000.0
            exposure = max(accept / denominator, 1.0e-30)
            angular = math.acos(cosine) - theta
            shape = math.exp(-0.5 * angular * angular / variance)
            amount = exposure * shape * strength
            angle_slope = (
                angular / (variance * math.sqrt(1.0 - cosine * cosine))
                if -1.0 + 1.0e-10 < raw_cos < 1.0 - 1.0e-10
                else 0.0
            )
            d_exposure = np.zeros(3)
            if accept / denominator > 1.0e-30:
                d_exposure = (
                    d_accept * (normals[i] - incidence * ray) / distance + 2.0 * exposure * delta
                ) / denominator
            spatial = (
                shape * strength * d_exposure
                - amount * angle_slope * (axes[j] - cosine * ray) / distance
            )
            directional = amount * angle_slope * ray
            d_energy = (
                exposure
                * shape
                * energy_response
                * (1.0 + energy_angle * (angular / variance - norm_angle))
            )
            d_variance = amount * (angular * angular / (2.0 * variance * variance) - norm_width)
            arrival = flight[j] + distance * DELAY_PER_MM
            weight = weights[j]
            rates[i] += weight * amount
            time_mass[i] += weight * amount * arrival
            for k in range(12):
                derivative = (
                    spatial[0] * dp[j, 0, k]
                    + spatial[1] * dp[j, 1, k]
                    + spatial[2] * dp[j, 2, k]
                    + directional[0] * da[j, 0, k]
                    + directional[1] * da[j, 1, k]
                    + directional[2] * da[j, 2, k]
                )
                if k == 9:
                    derivative += 1000.0 * (1.0 - x[10] * node) * d_energy + d_variance * vr
                elif k == 10:
                    derivative += -1000.0 * x[9] * node * d_energy + d_variance * vf
                elif k == 11:
                    derivative += d_variance * 2.0 * width2
                path_speed = ray[0] * dp[j, 0, k] + ray[1] * dp[j, 1, k] + ray[2] * dp[j, 2, k]
                d_arrival = flight_jacobian[j, k] - DELAY_PER_MM * path_speed
                grad_rate[i, k] += weight * derivative
                grad_time_mass[i, k] += weight * (arrival * derivative + amount * d_arrival)
    return rates, time_mass, grad_rate, grad_time_mass


@lru_cache(maxsize=None)
def inverse_speed(particle):
    return flight_integral(particle).derivative()


def flight(x, u, particle):
    start = 1000.0 * x[9]
    remaining = start * (1.0 - x[10] * u)
    integral = flight_integral(particle)
    speed = inverse_speed(particle)
    result = (integral(start) - integral(remaining)) / C
    jacobian = np.zeros((len(u), 12))
    inverse = speed(remaining)
    jacobian[:, 9] = (speed(start) - (1.0 - x[10] * u) * inverse) * (1000.0 / C)
    jacobian[:, 10] = (start * u / C) * inverse
    return result, jacobian


def evaluate(positions, normals, x, particle, order):
    """Return separately integrated core/tail yields, wavefronts and gradients."""
    water = material(particle)
    x = source.bounded_path(x, water["maximum_range_mm"])
    fraction = x[10]
    initial = 1000.0 * x[9]
    cutoff = float(
        np.clip((1.0 - water["margin_mm"] / initial) / max(fraction, 1.0e-300), 0.0, 1.0)
    )
    edges = source.material_panels(x, cutoff, water)
    base, weight = source.rule(order)

    def integrate(u, w):
        geometry = source.trajectory(x, u)
        state = source.states(
            x,
            u,
            water["distance"],
            water["energy_at"].c,
            water["scatter_at"].c,
            *source.angular_rule(),
            False,
            water["mass"],
            water["index"],
            *source.moment_table(),
            water["margin_mm"],
        )
        timing, slopes = flight(x, u, particle)
        return moments(positions, normals, x, u, w, geometry, state, timing, slopes)

    rates = np.zeros((2, len(positions)))
    time_mass = np.zeros_like(rates)
    dr = np.zeros((2, len(positions), 12))
    dm = np.zeros_like(dr)
    for i, (lo, hi) in enumerate(((0.0, cutoff), (cutoff, 1.0))):
        if lo == hi:
            continue
        section = edges[(edges >= lo) & (edges <= hi)]
        span = np.diff(section)[:, None]
        u = (section[:-1, None] + span * base).ravel()
        w = (span * weight).ravel()
        rates[i], time_mass[i], dr[i], dm[i] = integrate(u, w)
    if 0.0 < cutoff < 1.0:
        rate, mass, _, _ = integrate(np.array([cutoff]), np.ones(1))
        derivative = np.zeros(12)
        derivative[9] = water["margin_mm"] / (1000.0 * x[9] ** 2 * fraction)
        derivative[10] = -cutoff / fraction
        dr[0] += rate[:, None] * derivative
        dr[1] -= rate[:, None] * derivative
        dm[0] += mass[:, None] * derivative
        dm[1] -= mass[:, None] * derivative
    delta = positions - 1000.0 * x[:3]
    distance = np.maximum(1.0e-9, np.linalg.norm(delta, axis=1))
    centers = np.broadcast_to(DELAY_PER_MM * distance, rates.shape).copy()
    dt = np.zeros_like(dr)
    dt[:, :, :3] = -1000.0 * DELAY_PER_MM * delta / distance[:, None]
    valid = rates > 1.0e-30
    centers[valid] = time_mass[valid] / rates[valid]
    dt[valid] = (dm[valid] - centers[valid, None] * dr[valid]) / rates[valid, None]
    elapsed, slopes = flight(x, np.ones(1), particle)
    return rates, dr, centers, dt, float(elapsed[0]), slopes[0]
