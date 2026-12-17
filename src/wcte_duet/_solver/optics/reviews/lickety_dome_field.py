"""Reusable WCTE module-return field on the same source clocks as direct and wall light."""

from functools import lru_cache
from pathlib import Path
import json, math
import numpy as np
from numba import njit
from .coated_receiver import hierarchy, first_dome
from .geometry_wall_response import WallField
from .lickety_dome_kernel import load_kernel


@lru_cache(maxsize=1)
def module_field():
    p = Path(__file__).resolve().parents[1] / "tables"
    return load_kernel(p)


@njit(cache=True)
def illumination(v, d, beta, width, points, normal, area, mod, domes, axes, tree, optics):
    mass = np.zeros((len(points), len(optics)))
    clock = np.zeros_like(mass)
    inc = np.zeros(len(points))
    for i in range(len(points)):
        u = points[i] - v
        r = math.sqrt(u @ u)
        if r <= 0.03:
            continue
        u /= r
        cos = u @ normal[i]
        if cos <= 0.0:
            continue
        m, dist = first_dome(v, u, tree[0], tree[1], domes, axes)
        if m != mod[i] or abs(r - dist) > 1.0:
            continue
        inc[i] = cos
        t = math.acos(min(1.0, max(-1.0, d @ u)))
        omega = area[i] * cos / (r * r)
        for j in range(len(optics)):
            index, slow, extinction, dE = optics[j]
            ct = 1.0 / (beta * index)
            if ct >= 1.0:
                continue
            open0 = math.acos(ct)
            z = (t - open0) / width
            if abs(z) > 12.0:
                continue
            mass[i, j] = (
                omega
                * dE
                * math.sqrt(1.0 - ct * ct)
                * math.exp(-0.5 * z * z - r * extinction)
                / (2.0 * math.pi * math.sqrt(2.0 * math.pi) * width)
            )
            clock[i, j] = r * slow
    return mass, clock, inc


@njit(cache=True)
def integrate(weight, clock, cosine, A, T, B, grid, angular, internal, reference, shift):
    n, wl, nt = A.shape
    out = np.zeros((4, 3, nt))

    for i in range(n):
        if cosine[i] <= 0.0:
            continue
        u = min(1.0, cosine[i])
        h = min(len(grid) - 2, max(0, np.searchsorted(grid, u) - 1))
        f = (u - grid[h]) / (grid[h + 1] - grid[h])
        ang = (1.0 - f) * angular[h] + f * angular[h + 1]
        for j in range(wl):
            w = weight[i, j]
            if w <= 0.0:
                continue
            off = clock[i, j] + internal + shift
            for k in range(nt):
                q = w * A[i, j, k] * ang[B[i, j, k]]
                if q <= 0.0:
                    continue
                t = off + T[i, j, k]
                dt = t - reference[k]
                b = 0 if dt < 4.0 else 1 if dt < 9.0 else 2 if dt < 18.0 else 3
                out[b, 0, k] += q
                out[b, 1, k] += q * t
                out[b, 2, k] += q * t * t
    return out


class LicketyDomeField(WallField):
    def __init__(self):
        super().__init__()
        (
            self.pts,
            self.direction,
            self.panel_area,
            self.module,
            ids,
            self.factors,
            self.flight,
            self.outbin,
        ) = module_field()
        np.testing.assert_array_equal(ids, self.ids)
        self.tree = hierarchy(self.domes, self.dome_norm)
        path = Path(__file__).resolve().parents[1] / "tables" / "wcte_module_return.json"
        data = json.loads(path.read_bytes())
        self.angles = np.array(data["incidence_cosine"])
        self.lobes = np.array(data["angular_mode_probability"])
        self.internal = data["internal_delay_ns"]
        self.dome_cache = {}

    def path(self, point, direction, length, opening, width):
        fields = super().path(point, direction, length, opening, width)
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        v = np.asarray(point, float)
        L = float(length or 0.0)
        key = (v.tobytes(), d.tobytes(), L, float(opening), float(width))
        if key in self.dome_cache:
            return self.dome_cache[key]
        beta = np.clip(1.0 / (1.341 * np.cos(np.deg2rad(np.clip(opening, 7.0, 42.0)))), 0.745, 1.0)
        sigma = np.deg2rad(np.clip(width, 1.0, 28.0))
        offsets, order = (
            (
                0.5 * L * np.array([-0.7745966692414834, 0.0, 0.7745966692414834]),
                np.array([5.0, 8.0, 5.0]) / 18.0,
            )
            if L > 15.0
            else (np.zeros(1), np.ones(1))
        )
        t = np.where(
            fields[0][0] > 1.0e-26,
            fields[0][1],
            np.linalg.norm(v - self.frames[:, 0], axis=1) * 0.0046,
        )
        result = np.zeros((4, 3, len(self.ids)))
        for off, w in zip(offsets, order):
            mass, when, mu = illumination(
                v + off * d,
                d,
                beta,
                sigma,
                self.pts,
                self.direction,
                self.panel_area,
                self.module,
                self.domes,
                self.dome_norm,
                self.tree,
                self.optics,
            )
            result += w * integrate(
                mass,
                when,
                mu,
                self.factors,
                self.flight,
                self.outbin,
                self.angles,
                self.lobes,
                self.internal,
                t,
                off / (299.792458 * beta),
            )
        parts = fields.copy()
        for q, m, m2 in result:
            if q.sum() <= 1.0e-24:
                continue
            tau = m / np.maximum(q, 1.0e-35)
            stdev = np.sqrt(np.maximum(0.0, m2 / np.maximum(q, 1.0e-35) - tau * tau))
            parts.extend([(0.5 * q, tau - stdev), (0.5 * q, tau + stdev)])
        self.dome_cache[key] = parts
        return parts
