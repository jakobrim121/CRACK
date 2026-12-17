"""Evaluate a varying diffuse/return fraction with fixed pulse moments at all quadrature nodes."""

from math import log, exp, expm1, log1p
import numpy as np
from numba import njit
from scipy.special import roots_legendre, logsumexp
from ..optics.model.search.gated_photon_time import series, wavefront
from ..light.echo_selection import kernel, propagate, pulses
from ..optics.reviews.receiver_dispersion import (
    shifted_coefficients,
    GAIN_CONCENTRATION,
)
from ..optics.reviews.prompt_ownership import ownership, source_columns


@njit(cache=True)
def integrate(
    rate,
    clock,
    echo,
    grid,
    category,
    hit,
    time,
    width,
    lo,
    hi,
    offset,
    coef,
    corrected,
    r,
    p2,
    k,
    nodes,
):
    n, m = rate.shape
    ng = echo.shape[-1] - 1
    contribution = np.zeros((len(nodes), n))
    shares = np.zeros((len(nodes), len(time), ng))
    mom = np.zeros((len(nodes), len(time), 3))
    head = np.zeros_like(shares)
    late = np.zeros_like(shares)
    for i in range(n):
        a = hit[i]
        start = time[a] if a >= 0 else lo
        # Three terms: structured light, original uniform field and its replacement.
        mu = np.zeros(3)
        first = np.zeros(3)
        tail = np.zeros(3)
        inside = np.zeros(3)
        first_g = np.zeros((2, ng))
        late_g = np.zeros((2, ng))
        mu[1] = rate[i, 0]
        first[1] = mu[1] / (hi - lo)
        tail[1] = first[1] * (hi - start)
        inside[1] = tail[1]
        for j in range(1, m):
            v = rate[i, j]
            if v == 0.0:
                continue
            u, b, _ = wavefront(start - clock[i, j - 1], width[i])
            c = wavefront(hi - clock[i, j - 1], width[i])[1]
            mu[0] += v
            first[0] += u * v
            tail[0] += v * b
            inside[0] += v * max(0.0, b - c)
            g = category[j]
            if g >= 0:
                first_g[0, g] += v * u
                late_g[0, g] += v * max(0.0, b - c)
        for j in range(len(grid)):
            v = 0.0
            for g in range(ng + 1):
                v += echo[i, j, g]
            if v == 0.0:
                continue
            u, b, _ = wavefront(start - grid[j], width[i])
            c = wavefront(hi - grid[j], width[i])[1]
            mu[2] += v
            first[2] += v * u
            tail[2] += v * b
            inside[2] += v * max(0.0, b - c)
            if a < 0:
                continue
            for g in range(ng):
                x = echo[i, j, g + 1]
                first_g[1, g] += x * u
                late_g[1, g] += x * max(0.0, b - c)
        for h, y in enumerate(nodes):
            total = mu[0] + (1.0 - y) * mu[1] + y * mu[2]
            b = tail[0] + (1.0 - y) * tail[1] + y * tail[2]
            prompt = inside[0] + (1.0 - y) * inside[1] + y * inside[2]
            d = max(0.0, b - prompt)
            factor = 1.0 / (1.0 + total / k)
            base = -k * log1p(total / k)
            if a < 0:
                two = exp(base) * (1.0 + 1.0 / k) * factor * factor
                ll = -k * log1p(max(0.0, total - b) / k)
                hi_s = -k * log1p(max(0.0, total - d) / k)
                no1 = -k * log1p((total - r * b) / k)
                no2 = -k * log1p((total - r * d) / k)
                p = (
                    -expm1(ll)
                    + exp(no1)
                    - exp(hi_s) * expm1(no2 - hi_s)
                    + 0.5 * (p2 - r * r) * (b * b - d * d) * two
                )
                contribution[h, i] = log(max(p, 1.0e-300))
                continue
            begin, end = offset[a], offset[a + 1]
            density = first[0] + (1.0 - y) * first[1] + y * first[2]
            contribution[h, i] = (
                base
                + log(max(1.0e-300, density * factor))
                + series(b * factor, corrected, begin, end, 1, False)[0]
            )
            if density <= 1.0e-280 or b <= 1.0e-280:
                raise ArithmeticError("Degenerate photon moments")
            mom[h, a, 0] = b
            mom[h, a, 1] = prompt
            mom[h, a, 2] = factor
            first_weight = 1.0
            if prompt > 1.0e-8 * b:
                derivative = series(b, coef, begin, end, 1)[0]
                value = series(b, coef, begin, end, 0)[0]
                remainder = series(d, coef, begin, end, 0)[0]
                gap = log(max(-expm1(min(remainder - value, 0.0)), 1.0e-300))
                first_weight = exp(min(0.0, value + gap - derivative - log(prompt)))
            for g in range(ng):
                v = first_weight * (first_g[0, g] + y * first_g[1, g]) / density
                if prompt > 1.0e-280:
                    v += (1.0 - first_weight) * (late_g[0, g] + y * late_g[1, g]) / prompt
                head[h, a, g] = (first_g[0, g] + y * first_g[1, g]) / density
                if prompt > 1.0e-280:
                    late[h, a, g] = (late_g[0, g] + y * late_g[1, g]) / prompt
                shares[h, a, g] = v
    return shares, contribution, mom, head, late


def solve(ch, records, selection):
    f, win, reports = selection
    if f.shape[1] < 2:
        return
    r = records[next(i for i, item in enumerate(reports) if item is win)]
    if "_template" not in r or "_rates" not in r:
        return
    s = ch.selection
    ix = ch.model.ix
    t = r["_template"]
    rate = r["_rates"]
    tm = t.center + np.asarray(r["clocks"])[t.time_groups]
    groups = r.get("_kept", t.core_groups)
    if len(groups) != f.shape[1] - 1 or rate[:, 0].sum() < 1.0e-10:
        return
    category = np.full(rate.shape[1], -1, int)
    for j, g in enumerate(groups):
        for i in g:
            if i <= 0 or i >= len(category) or category[i] >= 0:
                return
            category[i] = j
    prior, _ = ownership(
        s.time,
        s.gate,
        rate[ix],
        tm[ix],
        s.width[ix],
        s.obs.offsets,
        s.obs.coefficients,
        source_columns([(0,)]),
    )
    if not np.allclose(
        np.column_stack([prior[:, list(g)].sum(1) for g in groups]), f[:, 1:], atol=2.0e-6, rtol=0.0
    ):
        return
    ids, mod, K = kernel()
    np.testing.assert_array_equal(ids, ch.model.active)
    lo, hi = s.gate
    length = int(round(hi - lo)) + 1
    packet = np.array(
        [
            pulses((ch.q * f[:, j])[:, None], s.time[:, None], mod[ix], lo, 1.0, length, K.shape[1])
            .reshape(K.shape[1], length)
            .T
            for j in range(f.shape[1])
        ]
    )
    assert abs(packet.sum() / ch.q.sum() - 1.0) < 1.0e-7
    echo = propagate(K, np.ascontiguousarray(packet))
    assert np.isfinite(echo).all() and echo.sum() > 0.0
    echo *= rate[:, 0].sum() / echo.sum()
    nodes, w = roots_legendre(10)
    nodes = 0.5 * (1.0 + nodes)
    k = GAIN_CONCENTRATION
    ob = s.obs
    shares, values, mom, head, late = integrate(
        np.ascontiguousarray(rate),
        np.ascontiguousarray(tm),
        np.ascontiguousarray(echo),
        lo + np.arange(echo.shape[1]),
        category,
        s.hit,
        s.time,
        s.width,
        lo,
        hi,
        ob.offsets,
        ob.coefficients,
        shifted_coefficients(ob, k),
        ob.r,
        ob.p2,
        k,
        np.r_[0.0, nodes],
    )
    scores = values.sum(1)
    ll = scores[1:] - scores[0] + np.log(0.5 * w)
    evidence = float(logsumexp(ll))
    mass = np.exp(ll - evidence)
    share = np.tensordot(mass, shares[1:], axes=1)
    P = np.column_stack([1.0 - share.sum(1), share])
    assert np.isfinite(P).all() and P.min() > -1.0e-6
    P = np.maximum(0.0, P)
    P /= P.sum(1, keepdims=True)
    return P, dict(evidence=evidence, mean=float(mass @ nodes)), mom[1:], head[1:], late[1:], mass
