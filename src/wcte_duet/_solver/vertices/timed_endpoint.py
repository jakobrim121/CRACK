"""Locate the light endpoint of an incident pion using charge and arrival time.

A two-segment representation separates the entry point and initial tangent
from angular diffusion in the water. All positions are in cm, times in ns.
"""

import math
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.optimize import minimize
from ..beam.beam_kink import water
from ..views.ranging_view import optics
from ..views.radiance_view import COEF, GAIN
from .. import detector_profile

C = 29.9792458
# The phase index sets the emission angle, whereas the group index sets
# the photon travel time. The original range table uses N as its phase index.
GROUP_INDEX = 1.388
PHASE_INDEX = 1.3456
INDEX_WIDTH = 0.0067
# A uniformly illuminated disk of radius 3.85 cm has projected variance R²/4.
APERTURE_VARIANCE = 3.705625
N = 1.344
CHARGE_DISPERSION = 1.0 + 1.0 / 5.113466869


@njit(cache=True)
def acceptance(mu):
    """Projected area of an unobstructed spherical cap and its derivative."""
    z = 34.597 / 53.0
    q = 1.0 - z * z
    if mu >= math.sqrt(q):
        return mu, 1.0
    if mu <= -math.sqrt(q):
        return 0.0, 0.0
    rim = math.sqrt(q - mu * mu)
    angle = math.atan2(rim, -mu * z)
    val = (math.atan2(rim, z) - z * rim + mu * q * angle) / (math.pi * q)
    der = (q * angle + mu * z * rim / (1.0 - mu * mu)) / (math.pi * q)
    return val, der


@njit(cache=True)
def evaluate(
    rays, pos, norm, charge, observed_time, noise, variance, width, timed, rates=None, response=None
):
    """Return the cost, the derivative for each path sample and the pedestal derivative.

    The rate estimate includes every live PMT, even when it saw no light.
    One measured time describes a pulse regardless of how bright it was.
    Differentiate the charge term and the conditional time density together.
    """
    # Back-propagate into the spatial position, local unit vector, cone
    # opening, log intensity and emission time for each quadrature point.
    g = np.zeros_like(rays)
    partials = np.empty_like(rays)
    values = np.empty((len(rays), 3))
    select = np.empty(len(rays), np.int64)
    val = 0.0
    pedestal_gradient = 0.0
    for i in range(len(pos)):
        # A common aperture is adequate for the initial solve. For the
        # refined solve, hold the receiver moments fixed during optimization.
        if response is None:
            extra, area, spread, shift = 0.0, 1.0, APERTURE_VARIANCE, 0.0
        else:
            extra, area, spread, shift = response[i]
        count = 0
        y = charge[i]
        rate_sum = noise
        timed_rate = noise
        for j in range(len(rays)):
            row = rays[j]
            x, yv, z = pos[i, 0] - row[0], pos[i, 1] - row[1], pos[i, 2] - row[2]
            distance2 = x * x + yv * yv + z * z
            if distance2 < 0.001:
                continue
            d = math.sqrt(distance2)
            x /= d
            yv /= d
            z /= d
            cos_angle = x * row[3] + yv * row[4] + z * row[5]
            if cos_angle < -0.2:
                continue
            theta = row[6] + shift
            var = width + extra + spread / distance2
            angular_error = math.acos(max(-1.0, min(1.0, cos_angle))) - theta
            if angular_error * angular_error > 45.0 * var:
                continue
            incidence = -(x * norm[i, 0] + yv * norm[i, 1] + z * norm[i, 2])
            a, da = acceptance(incidence)
            if a <= 1.0e-10:
                continue
            bright = (
                row[7]
                * area
                * a
                * math.sin(theta)
                * math.exp(-0.5 * angular_error * angular_error / var)
                / ((distance2 + 100.0) * math.sqrt(var))
            )
            rate_sum += bright
            timing = 1.0
            time_gradient = 0.0
            if timed and (y > 0.0 or rates is not None):
                residual = observed_time[i] - row[8] - GROUP_INDEX * d / C
                core = (
                    15.0
                    * math.exp(-0.5 * residual * residual / variance[i])
                    / math.sqrt(2 * math.pi * variance[i])
                )
                # A small broad component allows reflected or delayed light.
                timing = 0.95 * core + 0.05
                time_gradient = 0.95 * core * residual / (variance[i] * timing)
            timed_rate += bright * timing
            if rates is not None:
                continue
            select[count] = j
            count += 1
            values[j, 0] = bright
            values[j, 1] = timing
            values[j, 2] = time_gradient
            angular_slope = (
                angular_error / var / math.sqrt(max(1.0e-10, 1.0 - cos_angle * cos_angle))
            )
            delta = (angular_error * angular_error / var - 1.0) / var
            radial = 2.0 * d / (distance2 + 100.0) + delta * spread / (d * distance2)
            for k in range(3):
                r = (pos[i, k] - row[k]) / d
                partials[j, k] = (
                    radial * r
                    - angular_slope * (row[k + 3] - cos_angle * r) / d
                    + da / a * (norm[i, k] + incidence * r) / d
                )
                partials[j, k + 3] = angular_slope * r
            partials[j, 6] = 1.0 / math.tan(theta) + angular_error / var
            partials[j, 7] = 1.0
            partials[j, 8] = 0.0
        # The bend check needs only the per-channel rates at each fixed
        # optimum. Reuse the emission kernel without calculating derivatives.
        if rates is not None:
            rates[0, i] = rate_sum
            rates[1, i] = timed_rate
            continue
        val += rate_sum / CHARGE_DISPERSION
        rate = 1.0 / CHARGE_DISPERSION
        arrival = 0.0
        if y > 0:
            val -= y * math.log(rate_sum) / CHARGE_DISPERSION
            rate -= y / rate_sum / CHARGE_DISPERSION
            if timed:
                w = min(1.0, y / CHARGE_DISPERSION)
                val -= w * math.log(timed_rate / rate_sum)
                rate += w / rate_sum
                arrival = -w / timed_rate
        pedestal_gradient += rate + arrival
        for k in range(count):
            j = select[k]
            m, v, time_gradient = values[j]
            scale = m * (rate + v * arrival)
            for b in range(8):
                g[j, b] += scale * partials[j, b]
            w = m * v * arrival * time_gradient
            g[j, 8] += w
            if w:
                d = math.sqrt(distance_squared(pos[i], rays[j]))
                for b in range(3):
                    g[j, b] -= GROUP_INDEX / C * w * (pos[i, b] - rays[j, b]) / d
    return val, g, pedestal_gradient


@njit(cache=True)
def distance_squared(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def entrance_positions(pos, normal, lookup, live):
    """Locate the entrance to each tube, relative to the beam window.

    WCSim stores the centre of the glass sphere. See surveyed() and the
    module intersections in optics/reviews/trace_modules.py.
    The measured survey already records the entrance face. It also has
    missing tubes, so a 19-channel reshape is meaningful only in WCSim.
    """
    if live:
        return pos
    # Fit the known module radius to the 19 surveyed sphere centres.
    # Intersect the local tube axis with the module entrance surface.
    order = lookup[lookup >= 0]
    p = pos[order].reshape(-1, 19, 3)
    u = normal[order].reshape(-1, 19, 3)
    rad = np.array([27.1003, 26.7406])
    offsets = p[None, :, :, :] - u[None, :, :, :] * rad[:, None, None, None]
    error = np.max(np.linalg.norm(offsets - offsets.mean(axis=2, keepdims=True), axis=-1), axis=-1)
    kind = error.argmin(axis=0)
    if np.any(error.min(axis=0) >= 0.005):
        raise ValueError("The tube survey does not match the WCSim module geometry")
    shift = np.zeros(len(pos))
    shift[order] = np.repeat(np.array([33.2, 32.5603])[kind] - rad[kind], 19)
    return pos + shift[:, None] * normal


@lru_cache(2)
def medium(species):
    pos, normal, lookup, *_ = water(species)
    pos = entrance_positions(pos, normal, lookup, detector_profile.is_data())
    r, v, t = optics(species)
    # Interpolate the angular mean for the detected WCSim photon spectrum.
    phase = np.cos(t) * N
    t = np.arccos(np.clip(phase / PHASE_INDEX, 0.0, 1.0))
    return np.ascontiguousarray(pos), np.ascontiguousarray(normal), lookup, r, v, t


class OpticalPath:
    """Shared calibrated light, timing and range model for both paths."""

    def __init__(self, species, ids, q, t, share, timed):
        pos, normal, lookup, range_grid, v, angle_grid = medium(species)
        self.pos = pos
        self.norm = normal
        self.range = range_grid
        self.angle = angle_grid
        index = self.index = lookup[ids]
        y = self.light = np.bincount(index, weights=q * share / GAIN, minlength=len(pos))
        self.var = np.ones(len(y))
        self.var[index] = (1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355**2 + 0.4**2
        self.obs = np.zeros(len(y))
        self.obs[index] = t
        self.timed = timed
        self.response = None
        corrected = t - GROUP_INDEX * np.linalg.norm(pos[index], axis=1) / C
        w = np.minimum(2.0, q) * share
        order = np.argsort(corrected)
        self.clock = corrected[order[np.searchsorted(w[order].cumsum(), 0.5 * w.sum())]]
        self.scattering = v

    def illuminate(self, samples, parameters):
        """Convert the path into light and derivatives at the sample points."""
        k = self.length_slot
        a = parameters[k:]
        jacobian = self.jac[:, :, k:]
        length = a[0]
        residual = np.exp(a[1])
        remaining = residual + (1.0 - self.u) * length
        idx = np.clip(np.searchsorted(self.range, remaining), 1, len(self.range) - 1)
        slope = np.diff(self.angle)[idx - 1] / np.diff(self.range)[idx - 1]
        slope[remaining >= self.range[-1]] = 0.0
        # The opening changes with remaining range. The common angular
        # nuisance parameter is optical and does not alter pion transit time.
        theta = np.interp(remaining, self.range, self.angle)
        samples[:, 6] = theta + a[2]
        jacobian[:, 6, 0] = slope * (1.0 - self.u)
        jacobian[:, 6, 1] = slope * residual
        jacobian[:, 6, 2] = 1.0
        samples[:, 7] = np.exp(a[3]) * length / self.n * COEF / (2.0 * np.pi) ** 1.5
        # The brightness derivatives in evaluate are with respect to log rate.
        jacobian[:, 7, 3] = 1.0
        jacobian[:, 7, 0] = 1.0 / length
        seg = (PHASE_INDEX / C) * np.cos(theta) * length / self.n
        samples[:, 8] = a[5] + np.cumsum(seg) - 0.5 * seg
        delay = (
            (-PHASE_INDEX / C) * np.sin(theta)[:, None] * (length / self.n) * jacobian[:, 6, 0:2]
        )
        delay[:, 0] += seg / length
        jacobian[:, 8, 0:2] = delay.cumsum(axis=0) - 0.5 * delay
        jacobian[:, 8, 5] = 1.0

    def value(self, parameters):
        rays, ped, _ = self.rays(parameters)
        loss, g, pedestal_gradient = evaluate(
            rays,
            self.pos,
            self.norm,
            self.light,
            self.obs,
            ped,
            self.var,
            self.width,
            self.timed,
            response=self.response,
        )
        grad = np.einsum("ijk,ij->k", self.jac, g)
        grad[self.length_slot + 4] += pedestal_gradient * ped
        return loss + 0.5 * self.prior @ (
            parameters * parameters
        ), self.scale * grad + self.prior * parameters

    def fit(self, init=None, *, callback=None):
        fit = minimize(
            self.value,
            np.zeros_like(self.initial) if init is None else init,
            method="L-BFGS-B",
            jac=True,
            bounds=self.bounds,
            callback=callback,
            options=dict(ftol=1.0e-9, maxiter=self.iterations, gtol=0.0005, maxls=16),
        )
        parameters = fit.x
        _, ped, end = self.rays(parameters)
        a = self.initial + self.scale * parameters
        return dict(
            x=float(end[0]),
            y=float(end[1]),
            z=float(end[2]),
            length=a[self.length_slot],
            residual=np.exp(a[self.length_slot + 1]),
            score=-fit.fun,
            entry_x=a[0],
            entry_y=a[1],
            iterations=fit.nit,
            converged=fit.success,
        ), parameters


class Emission(OpticalPath):
    """A slowing pion with a single smooth-scattering approximation.

    Fit in units of the prior standard deviations. The length, residual
    range, clock and pedestal are free within the numerical bounds.
    """

    length_slot = 6
    iterations = 55

    # Parameter order is spot x,y, tangent x,y, deflection x,y, distance,
    # logarithmic residual range, angular offset, log yield, log pedestal,
    # and an event-specific clock.
    def __init__(self, species, ids, q, t, share, length, initial_range, timed=False):
        super().__init__(species, ids, q, t, share, timed)
        range_grid, v, angle_grid = self.range, self.scattering, self.angle
        self.n = max(8, 2 * int(math.ceil(length / 4.0)))
        self.u = (np.arange(self.n) + 0.5) / self.n
        self.part = np.minimum(self.u, 0.5)[:, None]
        self.half = self.u >= 0.5
        self.tail = np.maximum(self.u - 0.5, 0.0)[:, None]
        # Variance from transport in the fitted material. Do not derive
        # beam coordinates or momentum from a history or event label.
        spread = math.sqrt(
            max(
                1.0e-5,
                np.interp(initial_range, range_grid, v)
                - np.interp(max(0.5, initial_range - length), range_grid, v),
            )
        )
        midpoint_angle = np.interp(initial_range - length * 0.5, range_grid, angle_grid)
        # Dispersive broadening is larger when beta falls. The typical
        # width of the wavelength spectrum is 0.0067 in refractive index.
        dispersion = INDEX_WIDTH / (PHASE_INDEX * max(0.3, math.tan(midpoint_angle)))
        self.spectral_variance = dispersion**2
        self.width = self.spectral_variance + min(0.10, spread) ** 2 / 12.0
        spot = 7.7 / 2.0
        self.scale = np.array(
            [
                spot,
                spot,
                math.hypot(0.02, spread * 0.32),
                math.hypot(0.02, spread * 0.32),
                max(0.004, spread * 0.8),
                max(0.004, spread * 0.8),
                max(4.0, 0.12 * length),
                0.6,
                0.008,
                0.2,
                1.0,
                1.0,
            ]
        )
        self.prior = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        self.initial = np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                length,
                np.log(max(0.5, initial_range - length)),
                0.0,
                0.0,
                np.log(0.10 * self.light.sum() / len(self.light)),
                self.clock,
            ]
        )
        self.bounds = (
            [(-2, 2)] * 2
            + [(-3.0, 3.0)] * 4
            + [
                (
                    (max(0.75, length * 0.45) - length) / self.scale[6],
                    (min(282.0, 1.5 * length + 8.0) - length) / self.scale[6],
                ),
                (
                    max(-5.0, (np.log(0.3) - self.initial[7]) / 0.6),
                    min(5.0, (np.log(1500.0) - self.initial[7]) / 0.6),
                ),
                (-3.0, 3.0),
                (-2.0, 2.0),
                (-4.0, 2.3),
                (-4.0, 4.0),
            ]
        )
        self.jac = np.zeros((self.n, 9, 12))

    def rays(self, parameters):
        """Evaluate midpoint emission and the Jacobian for each path sample.

        A row holds position, unit tangent, cone half-angle, brightness
        and emission time. Integrate inverse speed along the slowing path
        to predict the time. The free clock absorbs the common event offset.
        """

        a = self.initial + self.scale * parameters
        length = a[6]
        jacobian = self.jac
        jacobian.fill(0.0)
        raw = np.array([[a[2], a[3], 1.0], [a[2] + a[4], a[3] + a[5], 1.0]])
        size = np.linalg.norm(raw, axis=1)
        u = raw / size[:, None]
        du = (np.eye(3)[None, :, :] - u[:, :, None] * u[:, None, :]) / size[:, None, None]
        x = self.part * u[0] + self.tail * u[1]
        samples = np.empty((self.n, 9))
        samples[:, :3] = length * x + np.r_[a[:2], 0.0]
        samples[:, 3:6] = u[self.half.astype(int)]
        jacobian[:, 0, 0] = 1.0
        jacobian[:, 1, 1] = 1.0
        jacobian[:, :3, 6] = x
        b0 = self.part[:, :, None] * du[0, :, :2]
        b1 = self.tail[:, :, None] * du[1, :, :2]
        jacobian[:, :3, 2:4] = length * (b0 + b1)
        jacobian[:, :3, 4:6] = length * b1
        jacobian[:, 3:6, 2:4] = du[self.half.astype(int), :, :2]
        jacobian[self.half, 3:6, 4:6] = du[1, :, :2]
        self.illuminate(samples, a)
        return samples, np.exp(a[10]), np.r_[a[:2], 0.0] + 0.5 * length * (u[0] + u[1])


def locate(ids, q, times, share, species="pion", *, search_bend=False):
    """Fit an endpoint with no dependence on simulated steps or labels."""
    from ..views.cessation_view import examine

    if not len(ids) or len(np.unique(ids)) != len(ids):
        return None
    if not np.isfinite(times).all() or (q @ share) <= 0.0:
        return None
    view = dict(
        beam_column=1, groups=dict(charges=q, pmt_ids=ids, fractions=np.c_[1.0 - share, share])
    )
    starts = examine(view, species)
    if not starts:
        return None
    light, cap = starts["light"], starts["cap"]
    seeds = [light]
    # The capped and full-charge profiles sometimes put their modes in
    # distinct range cells. Only pay for a second optimization in that case.
    if abs(cap["length"] - light["length"]) >= 6.0 or abs(cap["range"] - light["range"]) >= 12.0:
        seeds.append(cap)
    calibrated = species == "pion" and not detector_profile.is_data()
    estimates = []
    for seed in seeds:
        fit = Emission(species, ids, q, times, share, seed["length"], seed["range"])
        _, start = fit.fit()
        fit.timed = True
        point, optimum = fit.fit(start)
        if calibrated:
            # Brightness and visible length compensate one another. First
            # enforce the simulation light-yield envelope, then constrain
            # log yield with a width of 0.10 (half the parameter scale).
            fit.bounds[9] = (np.log(0.8) / 0.2, np.log(1.2) / 0.2)
            _, bounded = fit.fit(optimum)
            fit.prior[9] = 4.0
            point, optimum = fit.fit(bounded)
        if all(math.isfinite(point[name]) for name in ("x", "y", "z", "length", "score")):
            estimates.append((point, fit, optimum))
    if not estimates:
        return None
    estimate, model, parameters = max(estimates, key=lambda item: item[0]["score"])
    if calibrated:
        from .endpoint_response import refine

        revised = refine(model, parameters)
        if revised is not None:
            estimate = revised
    if calibrated and search_bend:
        from .scatter_endpoint import find_bend

        estimate["bend"] = find_bend(
            ids, q, times, share, seeds, max(light["length"], cap["length"])
        )
        if estimate["bend"] is None:
            from .entrance_light import estimate as entrance_depth

            estimate["entrance"] = entrance_depth(ids, q, share, estimate["z"])
    return estimate
