"""One-bounce blacksheet and direct PMT fields of the same finite charged path."""

from functools import lru_cache
from pathlib import Path
import json, math
import numpy as np
from numba import njit
from .spectral_tubes import apparatus, sample, cone_fields
from .light_competition import Template
from ..model.detector.wctering.likelihood.geometry import NORMALS


@lru_cache(maxsize=1)
def wall():
    root = Path(__file__).resolve().parents[1] / "tables"
    packets = []
    for f in sorted(root.glob("black-wall-*.npz")):
        with np.load(f) as z:
            if not packets:
                points, faces, area, ids = [z[k] for k in ("points", "faces", "areas", "hardware")]
            packets.append([z["point_index"], z["response"], z["flight"]])
    assert len(packets) == 16
    order = np.argsort(np.concatenate([a[0] for a in packets]))
    inds = np.sort(np.concatenate([a[0] for a in packets]))
    np.testing.assert_array_equal(inds, np.arange(len(points)))
    acc, tau = [
        np.ascontiguousarray(np.concatenate([a[k] for a in packets])[order]) for k in (1, 2)
    ]
    cal = json.loads((root / "blacksheet_water.json").read_bytes())
    wave = np.array([290.0, 325.0, 360.0, 400.0, 450.0, 520.0, 600.0, 660.0])
    refl = np.interp(1239.8419843320026 / wave, cal["energy_eV"], cal["reflectivity"])
    return ids, points, NORMALS[faces].copy(), area, acc, tau, refl


@njit(cache=True)
def patch_illumination(
    v, axis, beta, sigma, points, normal, area, domes, dome_norm, physical, refl
):
    n = len(points)
    nl = len(physical)
    weight = np.zeros((n, nl))
    clock = np.zeros((n, nl))
    for i in range(n):
        dr = points[i] - v
        d = math.sqrt(dr @ dr)
        if d <= 0.1:
            continue
        ray = dr / d
        co = ray @ normal[i]
        if co <= 0.0:
            continue
        hidden = False
        for j in range(len(domes)):
            dx = v - domes[j]
            b = dx @ ray
            h = b * b - (dx @ dx - 347.0**2)
            if h < 0.0:
                continue
            ds = -b - math.sqrt(h)
            if 0.001 < ds < d and (dx + ds * ray) @ dome_norm[j] >= 235.0:
                hidden = True
                break
        if hidden:
            continue
        theta = math.acos(min(1.0, max(-1.0, axis @ ray)))
        omega = area[i] * co / (d * d)
        gauss = 1.0 / (2.0 * math.pi * math.sqrt(2.0 * math.pi) * sigma)
        for j in range(nl):
            nw, inv, ab, de = physical[j]
            u = 1.0 / (beta * nw)
            if u >= 1.0:
                continue
            a = math.acos(u)
            off = (theta - a) / sigma
            if abs(off) > 12.0:
                continue
            # Frank–Tamm sin²(theta_C) and unit solid-angle cone density.
            weight[i, j] = (
                de
                * math.sqrt(max(0.0, 1.0 - u * u))
                * gauss
                * math.exp(-0.5 * off * off - d * ab)
                * omega
                * refl[j]
            )
            clock[i, j] = d * inv
    return weight, clock


@njit(cache=True)
def folded(weight, time, acc, tau, reference, offset):
    # Partition the calculated flight distribution in excess of the direct
    # time. Integrals in each interval keep their mass and first two moments.
    n, ng, nt = acc.shape
    out = np.zeros((4, 3, nt))
    for i in range(n):
        for w in range(ng):
            pre = weight[i, w]
            t0 = time[i, w] + offset
            if pre <= 0.0:
                continue
            for k in range(nt):
                q = pre * acc[i, w, k]
                if q <= 0.0:
                    continue
                t = t0 + tau[i, w, k]
                da = t - reference[k]
                j = 0 if da < 4.0 else 1 if da < 9.0 else 2 if da < 18.0 else 3
                out[j, 0, k] += q
                out[j, 1, k] += q * t
                out[j, 2, k] += q * t * t
    return out


class WallField:
    def __init__(self):
        self.ids, self.frames, self.rings, self.table, self.rho, self.optics = apparatus()
        hw, self.points, self.normal, self.area, self.acc, self.tau, self.refl = wall()
        np.testing.assert_array_equal(hw, self.ids)
        sel = np.unique(self.ids // 100, return_index=True)[1]
        self.domes = self.frames[sel, 0].copy()
        self.dome_norm = self.frames[sel, 3].copy()
        self.cache = {}

    def path(self, point, direction, length, opening, width):
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        point = np.asarray(point, float)
        length = float(length or 0.0)
        beta = np.clip(1.0 / (1.341 * np.cos(np.deg2rad(np.clip(opening, 7.0, 42.0)))), 0.745, 1.0)
        width = np.deg2rad(np.clip(width, 1.0, 28.0))
        key = (point.tobytes(), d.tobytes(), length, beta, width)
        if key in self.cache:
            return self.cache[key]
        offs, aq = (
            (
                0.5 * length * np.array([-0.7745966692414834, 0.0, 0.7745966692414834]),
                np.array([5.0, 8.0, 5.0]) / 18.0,
            )
            if length > 15.0
            else (np.zeros(1), np.ones(1))
        )
        D = np.zeros((2, len(self.ids)))
        echo = np.zeros((4, 3, len(self.ids)))
        for z, w in zip(offs, aq):
            v = point + z * d
            field = sample(v, self.frames, self.rings, self.table, self.rho, self.optics, beta)
            pr, r = cone_fields(field, d[None, :].copy(), width)
            light = pr[0].astype(float) * r[0]
            shift = z / (299.792458 * beta)
            tm = field[:, 14] + shift
            # For tubes geometrically hidden from the direct source, set the
            # reference to an unoccluded water flight to its dome center.
            radius = np.linalg.norm(self.frames[:, 0] - v, axis=1)
            direct = np.where(field[:, 21] > 0.0, tm, shift + radius * 0.0046)
            D[0] += w * light
            D[1] += w * light * tm
            incident, clock = patch_illumination(
                v,
                d,
                beta,
                width,
                self.points,
                self.normal,
                self.area,
                self.domes,
                self.dome_norm,
                self.optics,
                self.refl,
            )
            echo += w * folded(incident, clock, self.acc, self.tau, direct, shift)
        out = [(D[0], D[1] / np.maximum(1.0e-30, D[0]))]
        for m in echo:
            v = m[0]
            t = m[1] / np.maximum(1.0e-30, v)
            if v.sum() <= 1.0e-22:
                continue
            # Two equally weighted time nodes conserve the within-band variance
            # without adding any source, clock or yield parameter to the fit.
            spread = np.sqrt(np.maximum(0.0, m[2] / np.maximum(1.0e-30, v) - t * t))
            out.extend([(0.5 * v, t - spread), (0.5 * v, t + spread)])
        self.cache[key] = out
        return out

    def template(self, m, geometry, label, returned=True):
        shapes = [m.bg]
        times = []

        groups = []
        clock = []
        parameter = [0]

        n = len(geometry["axes"])
        fractions = np.array(geometry.get("weights", np.ones(n + 1)), float)
        fractions /= fractions.sum()
        if len(fractions) != n + 1:
            return None
        amplitude = [max(1.0e-7, fractions[0]) * m.total]
        lens = geometry.get("lengths_mm", [None] * n)
        if geometry.get("emission_model") == "full_water_line":
            return None
        for i, (v, d, L, o, w) in enumerate(
            zip(
                geometry["vertices"],
                geometry["axes"],
                lens,
                geometry["openings_deg"],
                geometry["widths_deg"],
            )
        ):
            fields = self.path(v, d, L, o, w)
            fields = fields if returned else fields[:1]
            whole = sum(a.sum() for a, t in fields)
            group = []
            if not np.isfinite(whole) or whole <= 1.0e-25:
                return None
            for a, t in fields:
                mass = a.sum()
                if mass <= 1.0e-25:
                    continue
                group.append(len(shapes))
                shapes.append(a / mass)
                times.append(t)
                clock.append(i)
                parameter.append(i + 1)
                amplitude.append(fractions[i + 1] * m.total * mass / whole)
            groups.append(tuple(group))
        dims = 1 + 8 * n + sum(bool(v and v > 0.1) for v in lens)
        return Template(
            label,
            np.asarray(shapes),
            np.column_stack(times),
            np.asarray(amplitude),
            tuple(groups),
            np.array(clock, int),
            dims,
            {},
            np.array(parameter, int),
        )
