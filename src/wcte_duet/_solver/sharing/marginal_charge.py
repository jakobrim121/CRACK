"""Prompt source shares conditional on the observed charge and first timestamp."""

from math import exp, log
import numpy as np
from numba import njit
from ..optics.model.search.gated_photon_time import series


@njit(cache=True)
def binomial(n, p, buffer):
    # Use the mode as the reference to avoid losing all mass at either endpoint.
    p = min(1.0, max(0.0, p))
    i = min(n, int((n + 1) * p))
    buffer[i] = 1.0
    total = 1.0
    if i:
        ratio = (1.0 - p) / p
        for j in range(i, 0, -1):
            buffer[j - 1] = buffer[j] * (j * ratio / (n + 1 - j))
            total += buffer[j - 1]
    if i < n:
        ratio = p / (1.0 - p)
        for j in range(i, n):
            buffer[j + 1] = buffer[j] * ((n - j) * ratio / (j + 1))
            total += buffer[j + 1]
    for j in range(n + 1):
        buffer[j] /= total


@njit(cache=True)
def put(a, n, frac, w):
    # Linear deposition gives exact marginal min-share gains at all n+1 boundaries.
    value = n * frac
    j = min(n, int(value))
    if j == n:
        a[j] += w
    else:
        q = value - j
        a[j + 1] += q * w
        a[j] += (1.0 - q) * w


@njit(cache=True)
def histograms(mom, first, late, omega, offsets, coef, counts, fine, corrected):
    m, nt, nr = first.shape
    refined = np.zeros((nt, nr, fine + 1))
    mean = np.zeros((nt, nr))
    uncertain = np.zeros(nt)
    check = 0.0
    lost = 0.0
    for i in range(nt):
        l = offsets[i]
        r = offsets[i + 1]
        mpe = r - l
        assert mpe > 0 and counts[i] >= 1
        buf = np.empty(mpe + 1)
        for h in range(m):
            w = omega[h]
            b = mom[h, i, 0]
            prompt = mom[h, i, 1]
            # One photon is already present. Posterior of how many more
            # were integrated by this digit, then thin to the reporting gate.
            rate = b * mom[h, i, 2] if corrected else b
            lr = log(max(1.0e-300, rate))
            norm = series(rate, coef, l, r, 1, False)[0]
            u = np.zeros(mpe)
            for extra in range(mpe):
                a = exp(coef[l + extra] + extra * lr + log(extra + 1.0) - norm)
                if a < 1.0e-15:
                    continue
                binomial(extra, prompt / b, buf)
                for j in range(extra + 1):
                    u[j] += a * buf[j]
            total = u.sum()
            lost = max(lost, abs(total - 1.0))
            assert abs(total - 1.0) < 1.0e-9
            u /= total
            uncertain[i] += w * (1.0 - u.max())
            for g in range(nr):
                head = min(1.0, max(0.0, first[h, i, g]))
                rest = min(1.0, max(0.0, late[h, i, g]))
                for j in range(mpe):
                    if u[j] < 1.0e-15:
                        continue
                    weight = u[j] * w
                    mean[i, g] += weight * (head + j * rest) / (1.0 + j)
                    binomial(j, rest, buf)
                    for t in range(j + 1):
                        a = weight * buf[t]
                        if a < 1.0e-16:
                            continue
                        for k in range(2):
                            factor = a * (head if k else 1.0 - head)
                            frac = (t + k) / (j + 1.0)
                            put(refined[i, g], fine, frac, factor)
        for g in range(nr):
            line = refined[i, g]
            sm = 0.0
            v = 0.0
            for j in range(fine, 0, -1):
                sm += line[j]
                v += sm
                line[j] = sm
            check = max(check, abs(v / fine - mean[i, g]))
    return refined[:, :, 1:], mean, check, lost


def allocate_table(gains, mu, counts, ids, q):
    from ..optics.reviews.expected_dice import settle
    from ..optics.reviews.photon_partition import allocate

    p = np.clip(mu, 0.0, 1.0)
    soft = np.column_stack([1.0 - p.sum(1), p])
    assert soft.min() > -1.0e-7
    soft = np.maximum(0.0, soft)
    soft /= soft.sum(1, keepdims=True)
    A = np.floor(allocate(soft, counts)[:, 1:] * counts[:, None] + 1.0e-10).astype(np.int64)
    after = (
        settle(counts, q, p, np.ascontiguousarray(gains), A, np.argsort(ids, kind="stable"))
        / counts[:, None]
    )
    return np.column_stack([1.0 - after.sum(1), after])


def assign(ob, answer, counts, ids, cap, note):
    from ..optics.reviews.receiver_dispersion import (
        shifted_coefficients,
        GAIN_CONCENTRATION,
    )
    from wcte_duet.support import apply
    from time import process_time

    start = process_time()
    _, _, mom, head, late, mass = answer
    coeff = shifted_coefficients(ob, GAIN_CONCENTRATION)
    table, mu, error, gap = histograms(mom, head, late, mass, ob.offsets, coeff, counts, 24, True)
    assert max(error, gap) < 1.0e-8
    fractions = allocate_table(table, mu, np.full_like(counts, 24), ids, cap)
    assert np.isfinite(fractions).all() and fractions.min() > -1.0e-10
    checked, state = apply(fractions, ids)
    note["posterior"] = dict(
        error=float(error), gap=float(gap), removed=state["removed"], cpu=process_time() - start
    )
    if not state["removed"]:
        return checked
