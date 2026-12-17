"""Integrate a charged path's direct and specular beam-window light."""

from dataclasses import dataclass

from numba import njit
import numpy as np

from ..bridge_soft_mesh.material import material
from .physical_pulse import flight_integral
from ..bridge_soft_mesh.source import (
    angular_rule,
    material_panels,
    moment_table,
    rule,
    states,
    trajectory,
)
from ..detector.wctering.receiver.point_source import cap
from ..detector.wctering.seeding.coherent_timing import C, N_GROUP


@dataclass(frozen=True)
class Window:
    # The water-facing surface in the detector survey frame, in mm.
    # WCSim v1.12.29 WCSimConstructBeamPipe.cc specifies the 77 mm radius.
    # A working optical coefficient is explicit so measured reflectivity
    # can replace the smooth simulation surface for real-data fits.
    z: float = -1348.763
    radius: float = 77.0
    reflectivity: float = 0.9
    thickness: float = 1.2
    flange_thickness: float = 8.0
    flange_radius: float = 100.0


def crosses_hardware(path, window=Window()):
    """Check the charged track against the surveyed pipe, window and flange."""
    axis = path[3:6] / np.linalg.norm(path[3:6])
    bend = path[6:9] - (axis @ path[6:9]) * axis
    turn = np.linalg.norm(bend)
    length = 1000.0 * path[9] * path[10]
    if 1000.0 * path[2] - length >= window.z + window.flange_thickness:
        return False
    segments = 16 if turn else 1
    centers = trajectory(path, np.linspace(0.0, 1.0, segments + 1))[0]
    # A curved arc stays within this distance of each chord. Shrink
    # the excluded volume before checking any chord near a surface.
    inset = length * turn / (8.0 * segments**2) + 1.0e-6
    flange_start = window.z - window.thickness - window.flange_thickness
    obstacles = (
        (-np.inf, flange_start, 0.0, window.radius),
        (flange_start, window.z, 0.0, window.flange_radius),
        (window.z, window.z + window.flange_thickness, window.radius, window.flange_radius),
    )
    for first, last in zip(centers[:-1], centers[1:], strict=True):
        if first[2] > last[2]:
            first, last = last, first
        dz = last[2] - first[2]
        for low, high, inner, outer in obstacles:
            low, high = low + inset, high - inset
            if low >= high or first[2] >= high or last[2] <= low:
                continue
            a, b = first[:2], last[:2]
            if dz > 0.0:
                a = first[:2] + max(0.0, (low - first[2]) / dz) * (last[:2] - first[:2])
                b = first[:2] + min(1.0, (high - first[2]) / dz) * (last[:2] - first[:2])
            chord = b - a
            length2 = chord @ chord
            closest = a if length2 == 0.0 else a + np.clip(-(a @ chord) / length2, 0.0, 1.0) * chord
            if closest @ closest < (outer - inset) ** 2 and (
                inner == 0.0 or max(a @ a, b @ b) > (inner + inset) ** 2
            ):
                return True
    return False


@njit(cache=True)
def rays(source, receiver, z, radius):
    """Return whether a direct ray is blocked and a specular ray is valid."""
    dz = receiver[2] - source[2]
    opposite = (source[2] - z) * (receiver[2] - z) < 0.0
    if opposite and dz != 0.0:
        u = (z - source[2]) / dz
        x = source[0] + u * (receiver[0] - source[0])
        y = source[1] + u * (receiver[1] - source[1])
        blocked = x * x + y * y <= radius * radius
    else:
        blocked = False
    a, b = source[2] - z, receiver[2] - z
    if a <= 0.0 or b <= 0.0:
        return blocked, False
    u = a / (a + b)
    x = source[0] + u * (receiver[0] - source[0])
    y = source[1] + u * (receiver[1] - source[1])
    return blocked, x * x + y * y <= radius * radius


@njit(cache=True)
def integrate(position, normal, points, axes, moments, weight, flight, core, z, radius, reflection):
    """Render one emission integral and its first two time moments per path."""
    rate = np.zeros((4, len(position)))
    time = np.zeros_like(rate)
    time2 = np.zeros_like(rate)
    for j in range(len(points)):
        source, axis = points[j], axes[j]
        theta, strength, variance = moments[j]
        for i in range(len(position)):
            receiver = position[i]
            blocked, mirror = rays(source, receiver, z, radius)
            dx, dy, dz = receiver - source
            for reflected in (0, 1):
                if (reflected == 0 and blocked) or (reflected == 1 and not mirror):
                    continue
                # Reflect the receiver across the plane. The emitter sees
                # the downward ray, while the tube sees the reflected ray.
                longitudinal = dz if reflected == 0 else 2.0 * z - receiver[2] - source[2]
                distance = np.sqrt(dx * dx + dy * dy + longitudinal * longitudinal)
                if distance <= 0.0:
                    continue
                rx, ry, rz = dx / distance, dy / distance, longitudinal / distance
                nz = rz if reflected == 0 else -rz
                incidence = -(rx * normal[i, 0] + ry * normal[i, 1] + nz * normal[i, 2])
                aperture = cap(incidence)[0]
                if aperture <= 0.0:
                    continue
                cosine = min(1.0, max(-1.0, rx * axis[0] + ry * axis[1] + rz * axis[2]))
                residual = np.arccos(cosine) - theta
                value = (
                    weight[j]
                    * strength
                    * aperture
                    * np.exp(-0.5 * residual**2 / variance)
                    / (distance**2 + 10000.0)
                )
                if reflected:
                    value *= reflection
                index = 2 * reflected + int(not core[j])
                arrival = flight[j] + N_GROUP * distance / C
                rate[index, i] += value
                time[index, i] += value * arrival
                time2[index, i] += value * arrival * arrival
    return rate, time, time2


def project(model, path, particle, order, *, window=Window()):
    """Render above- and below-margin light for both optical paths."""
    water = material(particle)
    ran = 1000.0 * path[9]
    length = ran * path[10]
    cut = np.clip((ran - water["margin_mm"]) / length, 0.0, 1.0)
    edges = material_panels(path, cut, water)
    start, span = edges[:-1], np.diff(edges)
    node, strength = rule(order)
    u = (start[:, None] + span[:, None] * node).ravel()
    weights = length * (span[:, None] * strength).ravel()
    points, axes, *_ = trajectory(path, u)
    value = states(
        path,
        u,
        water["distance"],
        water["energy_at"].c,
        water["scatter_at"].c,
        *angular_rule(),
        False,
        water["mass"],
        water["index"],
        *moment_table(),
        water["margin_mm"],
    )
    primitive = flight_integral(particle)
    elapsed = (primitive(ran) - primitive(np.maximum(ran - length * u, 0.0))) / C
    good = (value[:, 1] > 0.0) & (weights > 0.0)
    rate, first, second = integrate(
        model.pos,
        model.normals,
        points[good],
        axes[good],
        value[good][:, [0, 1, 6]],
        weights[good],
        elapsed[good],
        u[good] < cut,
        window.z,
        window.radius,
        window.reflectivity,
    )
    valid = rate > 1e-100
    time = np.divide(first, rate, out=np.zeros_like(first), where=valid)
    var = np.divide(second, rate, out=np.zeros_like(second), where=valid) - time**2
    return rate, time[:, model.ix].T, np.maximum(var[:, model.ix].T, 0.0)
