"""Directional PMT transfer from polarized finite-distance WCTE optical integrals."""

from functools import lru_cache
from pathlib import Path
import math, json
import numpy as np
from numba import njit
from ..model.detector.wctering.likelihood.geometry import active_geometry


@lru_cache(maxsize=2)
def apparatus(directory=None):
    from wcte_duet._solver import detector_profile

    if detector_profile.is_data():
        return None
    here = Path(directory) if directory is not None else Path(__file__).resolve().parent
    with np.load(here / "polarized_transfer.npz") as q:
        transfer = q["fields"]
        rho = q["ratio"]
        waves = q["wavelength"]
    from ..model.detector.wctering.likelihood import geometry

    cal = json.loads(
        (
            Path(geometry.__file__).resolve().parents[1] / "assets/optics/wcsim_water_optics.json"
        ).read_bytes()
    )
    wc = cal["water"]
    gr = cal["group_velocity_g4_10_7_2"]
    en = cal["constants"]["hc_standard_eV_nm"] / waves
    idx = np.interp(en, wc["energy_eV"], wc["phase_refractive_index"])
    nv = 1.0 / np.interp(en, gr["energy_eV"], gr["velocity_mm_per_ns"])
    absorb = sum(
        1.0 / np.interp(en, wc["energy_eV"], wc[k])
        for k in ("absorption_length_mm", "rayleigh_length_mm")
    )
    # Frank–Tamm emission is uniform in photon energy at fixed refractive index.
    weight = np.abs(np.gradient(en))
    weight[[0, -1]] *= 0.5
    physical = np.ascontiguousarray(np.stack([idx, nv, absorb, weight], axis=1))
    g = np.loadtxt(here / "tubes_native.tsv")
    hw = (g[:, 1] * 100 + g[:, 2] - 1).astype(int)
    order = np.argsort(hw)
    hw = hw[order]
    g = g[order]
    ids, pos, norm = active_geometry()
    matched = np.searchsorted(hw, ids)
    np.testing.assert_array_equal(hw[matched], ids)
    xyz = g[:, 3:6] * 10.0 + [0.0, 424.76249695, 0.0]
    axis = g[:, 6:9].copy()
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    frames = np.zeros((len(hw), 4, 3))
    rings = np.where(hw % 100 == 0, 0, np.where(hw % 100 <= 6, 1, 2))
    for slot in np.unique(hw // 100):
        sel = np.flatnonzero(hw // 100 == slot)
        main = axis[sel[0]]
        centers = xyz[sel] - 267.406 * axis[sel]
        if len(sel) != 19 or np.linalg.norm(centers - centers.mean(0), axis=1).max() > 0.01:
            return None
        frames[sel, 0] = centers.mean(0) - 3.597 * main
        xy = axis[sel] - (axis[sel] @ main)[:, None] * main
        xy[0] = xy[1]
        xy /= np.linalg.norm(xy, axis=1)[:, None]
        frames[sel, 1] = xy
        frames[sel, 2] = np.cross(main, xy)
        frames[sel, 3] = main
    return (
        ids,
        np.ascontiguousarray(frames[matched]),
        np.ascontiguousarray(rings[matched]),
        transfer,
        rho,
        physical,
    )


@njit(cache=True)
def sample(v, frames, rings, transfer, rho, physical, beta):
    """Wavelength-interpolated response, launch moments, timing and cone dispersion."""
    nr = len(rings)
    out = np.zeros((nr, 22))
    for i in range(nr):
        frame = frames[i]
        d = v - frame[0]
        dist = math.sqrt(d @ d)
        # A ray born inside the supporting sphere cannot enter its convex outer
        # water/acrylic interface from the water side.
        if dist <= 347.0:
            continue
        u = d / dist
        mu = max(-1.0, min(1.0, u @ frame[3]))
        x = u @ frame[1]
        y = u @ frame[2]
        sign = 1.0 if y >= 0.0 else -1.0
        phi = math.atan2(abs(y), x)
        az = phi * 15.0 / math.pi
        th = math.acos(mu) * 30.0 / math.pi
        ip = min(14, int(az))
        it = min(29, int(th))
        fx = az - ip
        ft = th - it
        ratio = 347.0 / dist
        ir = min(len(rho) - 2, max(0, np.searchsorted(rho, ratio) - 1))
        fr = min(1.0, max(0.0, (ratio - rho[ir]) / (rho[ir + 1] - rho[ir])))
        weighted = np.zeros(13)
        A = np.zeros(3)
        moment = 0.0
        moment2 = 0.0
        epoch = 0.0
        rs = rings[i]
        for j in range(len(physical)):
            nw, inv, ab, de = physical[j]
            sin2 = 1.0 - 1.0 / (beta * nw) ** 2
            if sin2 <= 0.0:
                continue
            opening = math.acos(1.0 / (beta * nw))
            q = de * sin2 * math.exp(-dist * ab) / max(dist**2, 1.0)
            vals = np.zeros((3, 13))
            for r in range(2):
                for t in range(2):
                    for a in range(2):
                        w = (
                            q
                            * (fr if r else 1.0 - fr)
                            * (ft if t else 1.0 - ft)
                            * (fx if a else 1.0 - fx)
                        )
                        b = transfer[rs, ir + r, j, it + t, ip + a]
                        for h in range(3):
                            for c in range(13):
                                vals[h, c] += w * b[h, c]
            mean = (vals[0] + vals[1]) * 0.5
            weighted += mean
            A += vals[:, 0]
            epoch += mean[0] * dist * inv + mean[1]
            moment += mean[0] * opening
            moment2 += mean[0] * opening**2
        flux = weighted[0]
        if flux < 1.0e-25:
            continue
        weighted /= flux
        theta = moment / flux
        # Convert the ray displacement and covariance to the global coordinate frame.
        B = weighted[3:6].copy()
        cov = np.empty((3, 3))
        h = 6
        for b in range(3):
            for l in range(b, 3):
                cov[b, l] = weighted[h] - B[b] * B[l]
                cov[l, b] = cov[b, l]
                h += 1
        rot = frame[1:].copy()
        rot[1] *= sign
        ray = -weighted[2] * u + rot.T @ B / dist
        ray /= math.sqrt(ray @ ray)
        C = rot.T @ cov @ rot / (dist * dist)
        s = -math.sin(phi) * rot[0] + math.cos(phi) * rot[1]
        # Parallel-transport the local s axis onto the mean emitting ray.
        vr = np.cross(-u, ray)
        jv = np.cross(vr, s)
        s += jv + np.cross(vr, jv) / max(1.0e-16, 1.0 - u @ ray)
        # Reflection through the surveyed meridian reverses handedness. The
        # +45 degree table represents S plus the reflected canonical P.
        pol = sign * np.cross(ray, s)
        row = out[i]
        row[:3] = ray
        row[3:6] = s
        row[6:9] = pol
        row[9:12] = A
        row[12] = theta
        row[13] = max(0.0, moment2 / flux - theta * theta)
        row[14] = epoch / flux
        row[15:21] = np.array([C[0, 0], C[0, 1], C[0, 2], C[1, 1], C[1, 2], C[2, 2]])
        row[21] = flux
    return out


@njit(cache=True)
def cone_fields(opt, axes, width):
    D = np.zeros((len(axes), len(opt)), np.float32)
    absolute = np.zeros(len(axes))
    for j, a in enumerate(axes):
        val = np.zeros(len(opt))
        for i, row in enumerate(opt):
            if row[21] <= 0.0:
                continue
            ray = row[:3]
            co = min(1.0, max(-1.0, ray @ a))
            sin2 = max(0.0, 1.0 - co * co)
            if sin2 < 1.0e-12:
                area = row[21]
                var = 0.5 * (row[15] + row[18] + row[20])
            else:
                tx, ty, tz = (a - co * ray) / math.sqrt(sin2)
                v = (
                    row[15] * tx * tx
                    + row[18] * ty * ty
                    + row[20] * tz * tz
                    + 2.0 * (row[16] * tx * ty + row[17] * tx * tz + row[19] * ty * tz)
                )
                var = max(0.0, v)
                es = row[3:6] @ a
                ep = row[6:9] @ a
                norm = es * es + ep * ep
                mixed = row[11] - 0.5 * (row[9] + row[10])
                lim = math.sqrt(max(0.0, row[9] * row[10]))
                cross = max(-lim, min(lim, mixed))
                area = (row[9] * es * es + row[10] * ep * ep + 2.0 * cross * es * ep) / max(
                    1.0e-16, norm
                )
            v = width**2 + row[13] + var
            offset = math.acos(co) - row[12]
            val[i] = (
                max(0.0, area)
                * math.exp(-0.5 * offset * offset / v)
                / (math.sqrt(v) * max(1.0e-8, math.sin(row[12])))
            )
        size = val.sum()
        if size > 0.0:
            D[j] = val / size
            # Density in solid angle at fixed Cherenkov opening. The angular
            # normalizer also enters the relative weight along a finite track.
            absolute[j] = size / (2.0 * math.pi * math.sqrt(2.0 * math.pi))
    return D, absolute
