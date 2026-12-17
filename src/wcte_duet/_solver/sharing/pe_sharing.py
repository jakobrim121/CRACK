"""Discrete incident light at ambiguous receivers. Measured inputs only.

Integrate the calibrated gain law over the latent photoelectron count, with
a Jeffreys intensity prior. Compare the posterior median, the conditional
Dice ratio of expectations and a distinct local-coincidence alternative.
"""

from pathlib import Path
import json
from functools import lru_cache
import numpy as np
from scipy.special import gammaln


@lru_cache(None)
def config():
    root = Path(__file__).resolve().parents[1]
    path = root / "optics/model/calibrated_response/response_parameters.json"
    return json.loads(path.read_bytes())


@lru_cache(None)
def count_grid():
    n = np.arange(1, 33, dtype=float)
    m, k = np.tril_indices(33)
    use = m > 0
    m = m[use]
    k = k[use]
    order = np.argsort(k / m)
    m, k = m[order], k[order]
    return n, m, k, gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1), k / m


def posterior(q):
    c = config()
    n, _, _, _, _ = count_grid()
    a = c["gamma_shape_per_photon"]
    scale = c["mean_charge_per_photon"] / a
    miss = c["miss_one_photon"] ** n
    miss[1] = c["miss_two_photons"]
    z = q[:, None]
    k = a * n
    lh = (k - 1) * np.log(z) - z / scale - gammaln(k) - k * np.log(scale) + np.log1p(-miss)
    rho = np.interp(
        q, c["single_photon_charge_grid"], c["single_photon_positive_density"], left=0.0, right=0.0
    )
    with np.errstate(divide="ignore"):
        lh[:, 0] = np.log((1.0 - miss[0]) * rho)
    lh += gammaln(n + 0.5) - gammaln(n + 1)
    h = np.exp(lh - lh.max(1)[:, None])
    h /= h.sum(1)[:, None]
    assert np.max(h[:, -2:].sum(1)) < 1.0e-8 and np.isfinite(h).all()
    return h
