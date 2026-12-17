"""Separate explicit large electron--nucleus scatters from soft multiple scattering in water."""

from functools import lru_cache
import numpy as np
from numba import njit
from scipy.special import ndtri, roots_legendre
from scipy.stats import poisson, qmc


@lru_cache(maxsize=256)
def uniforms(n):
    return qmc.Sobol(d=5 * n, scramble=True, seed=71293).random_base2(6).reshape(-1, n, 5)


@lru_cache(maxsize=1)
def integrator():
    return roots_legendre(24)


def material_rates(energies, step, cut):
    mass = 0.51099895
    p2 = energies * (energies + 2.0 * mass)
    beta2 = p2 / (energies + mass) ** 2
    # Mott cross section integrated in x=sin^2(theta/2) and over azimuth.
    # The water molecule supplies two hydrogen and one oxygen nucleus.
    molecule = 0.9982e-3 * 6.02214076e23 / 18.01528
    coefficient = molecule * (2.0 + 8.0**2) * np.pi * (1.43996455e-12) ** 2 / (p2 * beta2)
    a = max(1.0e-8, np.sin(cut * 0.5) ** 2)
    total = 1.0 / a - 1.0 - beta2 * np.log(1.0 / a)
    length = coefficient * step
    # Remove the projected second moment of the explicit hard scattering
    # from the existing material transport variance, once per transverse axis.
    nodes, weight = integrator()
    ln = 0.5 * np.log(1.0 / a)
    x = np.exp(-ln + ln * nodes)
    angle = 2.0 * np.arcsin(np.sqrt(x))
    projected = 0.5 * angle**2
    moment = ln * ((1.0 / x[None, :] - beta2[:, None]) * projected) @ weight
    return a, length * total, length * moment, beta2


@njit(cache=True)
def largest_angle(a, beta2, p):
    lo = a
    hi = 1.0
    norm = 1.0 / a - 1.0 + beta2 * np.log(a)
    for j in range(28):
        mid = np.sqrt(lo * hi)
        cdf = (1.0 / a - 1.0 / mid - beta2 * np.log(mid / a)) / norm
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 2.0 * np.arcsin(np.sqrt(0.5 * (lo + hi)))


@lru_cache(maxsize=256)
def strata_nodes(dimension, exponent, seed):
    return qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(exponent)


@njit(cache=True)
def exact_marks(variates, gaussian, valid_counts, cumulative, a, beta2, sigma):
    output = gaussian.copy()
    for i in range(len(output)):
        for j in range(valid_counts[i]):
            s = min(len(sigma) - 1, np.searchsorted(cumulative, variates[i, j, 0], side="right"))
            angle = largest_angle(a, beta2[s], variates[i, j, 1])
            direction = 2.0 * np.pi * variates[i, j, 2]
            output[i, s, 0] += angle * np.cos(direction)
            output[i, s, 1] += angle * np.sin(direction)
        for s in range(len(sigma)):
            output[i, s] /= max(1.0e-12, sigma[s])
    return output


def stratified_increments(path, sigma, step, cut):
    """Integrate the hard-turn tail under its independent physical Poisson law."""
    from ..model.bridge_soft_mesh.material import material

    water = material("electron")
    n = len(sigma)
    energy = water["energy_at"](1000.0 * path[9] - (np.arange(n) + 0.5) * step)
    a, rate, var, beta2 = material_rates(energy, step, cut)
    expected = rate.sum()
    probabilities = (
        np.exp(-expected),
        expected * np.exp(-expected),
        float(poisson.sf(1, expected)),
    )
    cumulative = np.cumsum(rate) / max(expected, 1.0e-300)
    scale = np.sqrt(np.maximum(0.0, sigma * sigma - var))
    samples = []
    weights = []
    for stratum, probability in enumerate(probabilities):
        if probability < 1.0e-10:
            continue
        exponent = 6 if stratum == 0 else 5
        if stratum == 2:
            q = strata_nodes(1, exponent, 36123)[:, 0]
            counts = np.asarray(poisson.isf(probability * (1.0 - q), expected), dtype=np.int64)
        else:
            counts = np.full(1 << exponent, stratum, dtype=np.int64)
        count = int(counts.max())
        uniforms = strata_nodes(2 * n + 3 * count, exponent, 48120 + stratum)
        soft = (
            ndtri(np.clip(uniforms[:, : 2 * n], 1.0e-12, 1.0 - 1.0e-12)).reshape(-1, n, 2)
            * scale[None, :, None]
        )
        marks = uniforms[:, 2 * n :].reshape(len(counts), count, 3)
        samples.append(exact_marks(marks, soft, counts, cumulative, a, beta2, sigma))
        weights.append(np.full(len(soft), probability / len(soft)))
    weights = np.concatenate(weights)
    return np.concatenate(samples), weights / weights.sum()
