"""Compound-Poisson likelihood of each measured charge, including silent PMTs.
Use calibrated single PE response, gamma approximation beyond the first,
and the calibrated loss for one, two and larger PE counts. No fitted labels.
"""

import numpy as np
from ..sharing.pe_sharing import config
from scipy.special import gammaln


class Receivers:
    def __init__(self, q):
        c = config()
        self.gain = c["mean_charge_per_photon"]
        a = c["gamma_shape_per_photon"]
        self.q = q = np.asarray(q)
        self.disp = 1.0 + 1.0 / a
        self.off = np.flatnonzero(q <= 0.0)
        self.on = hit = np.flatnonzero(q > 0.0)
        self.survive = 1.0 - c["miss_one_photon"]
        self.corr = 0.5 * (c["miss_two_photons"] - c["miss_one_photon"] ** 2)
        # Photon count sum. Bound from the pulse height, extending above
        # the main probability mass even for pulses of 100 PE or more.
        high = q[hit].max(initial=1.0) / self.gain
        self.n = n = np.arange(1, 1 + max(30, int(np.ceil(high + 12.0 * np.sqrt(high / a) + 15.0))))
        scale = self.gain / a
        k = n * a
        loss = c["miss_one_photon"] ** n
        loss[1] = c["miss_two_photons"]
        z = q[hit, None]
        y = np.log1p(-loss) + (k - 1.0) * np.log(z) - z / scale - gammaln(k) - k * np.log(scale)
        p = np.interp(
            q[hit],
            c["single_photon_charge_grid"],
            c["single_photon_positive_density"],
            left=0.0,
            right=0.0,
        )
        with np.errstate(divide="ignore"):
            y[:, 0] = np.log(p * (1.0 - loss[0]))
        self.base = y - gammaln(n + 1.0)

    def quiet(self, mu):
        # e^(-s mu) plus the correction for a measured two-PE miss rate.
        c = self.corr * mu * np.exp(-(1.0 - self.survive) * mu)
        v = c * mu
        return -self.survive * mu + np.log1p(v), -self.survive + (
            2.0 * c - (1.0 - self.survive) * v
        ) / (1.0 + v)

    def occupancy(self, mu):
        a, b = self.quiet(mu)
        i = self.on
        p = -np.expm1(a[i])
        b[i] = -b[i] * np.exp(a[i]) / p
        a[i] = np.log(p)
        return a, b

    def pulse(self, mu):
        z = self.on
        a, b = self.quiet(mu)
        M = mu[z]
        log = self.base + np.log(M[:, None]) * self.n
        peak = log.max(1)
        v = np.exp(log - peak[:, None])
        w = v.sum(1)
        a[z] = peak + np.log(w) - M
        b[z] = (v @ self.n) / (w * M) - 1.0
        return a, b

    def split(self, m0, m1):
        l0 = self.pulse(m0)[0]
        l1 = self.pulse(m1)[0]
        o0 = self.occupancy(m0)[0]
        o1 = self.occupancy(m1)[0]
        return l1 - l0, o1 - o0
