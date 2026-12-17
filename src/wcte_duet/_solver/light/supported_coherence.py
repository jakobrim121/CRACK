"""A conditional inference on digit times using only measured ring assignments and geometry."""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.special import ndtr, logsumexp, roots_legendre
from scipy.interpolate import CubicSpline
from ..optics.model.detector.wctering.seeding.coherent_timing import C, N_GROUP
from ..optics.model.detector.wctering.likelihood.geometry import NORMALS, UPPER, BOX
from scipy.optimize import minimize


def fit_point(pos, w, t):
    speed = N_GROUP * 1000.0 / C

    def calculate(x):
        d = x[:3] - pos
        radius = np.maximum(0.0001, np.linalg.norm(d, axis=1))
        err = x[3] + speed * radius - t
        loss = np.sqrt(1.0 + err**2)
        dt = w * err / loss
        grad = np.r_[speed * (dt / radius) @ d, dt.sum()]
        outside = np.maximum(0.0, NORMALS @ x[:3] - UPPER)
        grad[:3] += 2.0e4 * outside @ NORMALS
        return float(w @ (loss - 1.0) + 1.0e4 * (outside @ outside)), grad

    z = np.r_[np.zeros(3), w @ (t - speed * np.linalg.norm(pos, axis=1))]
    fit = minimize(
        calculate,
        z,
        method="L-BFGS-B",
        jac=True,
        bounds=[*BOX, (None, None)],
        options=dict(maxiter=90, ftol=1.0e-13, gtol=1.0e-6),
    )
    x = fit.x if np.isfinite(fit.fun) and fit.fun <= calculate(z)[0] else z
    gap = np.max(NORMALS @ x[:3] - UPPER)
    if gap > 0.0:
        x[:3] /= 1.0 + np.max((NORMALS @ x[:3] - UPPER) / UPPER)
    dt = t - x[3] - speed * np.linalg.norm(pos - x[:3], axis=1)
    return x, dict(
        rms=float(np.sqrt(w @ (dt**2))),
        loss=float(calculate(x)[0]),
        face=float(np.min(UPPER - NORMALS @ x[:3])),
        status=int(fit.status),
    )


from time import process_time


def jitter(charge):
    # Same measured readout law as the verified SKI response in ski_readout.
    q = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0]
    y = [
        1.1654,
        0.61088,
        0.4186,
        0.32532,
        0.26484,
        0.23084,
        0.20969,
        0.19297,
        0.17716,
        0.17046,
        0.15455,
        0.1427,
        0.13699,
        0.13229,
    ]
    electronics = CubicSpline(q, y)(np.clip(np.asarray(charge) / 0.985, 0.5, 4.0))
    return np.sqrt((1.5**2 + electronics**2) / 2.355**2 + 0.1**2 / 12.0)


def tail(A):
    """Probability of reaching the requested support, one row per light fraction.

    Each column represents an independent, distinct PMT. Accumulate the
    tail directly to keep small probabilities accurate.
    """
    minimum = minimum_pmts()
    if minimum > A.shape[1]:
        return np.zeros(len(A))
    p = np.zeros((len(A), minimum))
    p[:, 0] = 1.0
    v = np.zeros(len(A))
    for h in A.T:
        v += h * p[:, -1]
        p[:, 1:] += (p[:, :-1] - p[:, 1:]) * h[:, None]
        p[:, 0] *= 1.0 - h
    assert np.min(p) > -1.0e-9 and np.max(abs(v + p.sum(1) - 1.0)) < 1.0e-8
    return v


def infer(Q, T, ids, X, F, gate, npe):
    start = process_time()
    Z = F[:, 1:]
    weight = np.minimum(Q, 2.0)
    tot = weight @ Z
    assert len(tot) >= 2 and (tot > 0.0).all()
    j = int(np.argmin(tot))
    weak = Z[:, j]
    ix = weak > 1.0e-10
    assert len(np.unique(ids[ix])) == ix.sum()
    t = T[ix]
    x = X[ix]
    a = weak[ix]
    n = npe[ix]
    lo, hi = gate
    assert np.all(t >= lo) and np.all(t < hi)
    sig = jitter(Q[ix])
    uniform = np.full_like(sig, 1.0 / (hi - lo))
    assert np.min(n) >= 1 and np.min(a) > 0.0
    ng = 1000.0 * N_GROUP / C

    def pulse(y):
        y = y * weight
        good = y > 1.0e-10
        p, _ = fit_point(X[good], y[good] / y[good].sum(), T[good])
        arrival = p[3] + ng * np.linalg.norm(x - p[:3], axis=1)

        def dens(mean, width):
            norm = np.maximum(1.0e-18, ndtr((hi - mean) / width) - ndtr((lo - mean) / width))
            return np.exp(-0.5 * ((t - mean) / width) ** 2) / (np.sqrt(2.0 * np.pi) * width * norm)

        narrow = dens(arrival, sig)
        late = dens(arrival + 1.5, np.sqrt(sig * sig + 9.0))
        return 0.84 * narrow + 0.16 * late, late, p

    S, B, pos = pulse(weak)
    remaining = F[ix, 0] * uniform
    strong = int(np.argmax(tot))
    leader = None
    if strong == j:
        strong = int(np.argmax(np.where(np.arange(len(tot)) == j, -1.0, tot)))
    for k, y in enumerate(Z.T):
        if k == j:
            continue
        density = pulse(y)[0]
        remaining += Z[ix, k] * density
        if k == strong:
            leader = density
    assert leader is not None
    ref = dict(
        index=j,
        leader=strong,
        mass=float(tot[j]),
        pmts=int(ix.sum()),
        point=pos.tolist(),
        choices={},
    )
    # Conditional on this geometry, test the fraction of the assigned
    # PE belonging to the candidate front. All other sources are retained.
    for label, null in (("late", B),):
        d = {}
        for nodes in (16, 32):
            h, w = roots_legendre(nodes)
            h = 0.5 * (h + 1.0)[:, None]
            existing = remaining[None, :] + (1.0 - h) * a * null
            incoming = h * a * S
            density = np.maximum(existing + incoming, 1.0e-300)
            ll = np.log(density).sum(1) + np.log(0.5 * w)
            post = np.exp(ll - logsumexp(ll))
            first = incoming / density
            present = 1.0 - (1.0 - first) * np.power(np.maximum(0.0, 1.0 - a * h), n - 1)
            yes = tail(present)
            # Each coherent photon is among the assigned photons. A
            # delayed photon may be assigned too. First marginalize the
            # two nested support probabilities over the same brightness.
            membership = (incoming + (1.0 - h) * a * null) / density
            base_tube = 1.0 - (1.0 - membership) * np.power(np.maximum(0.0, 1.0 - a), n - 1)
            available = tail(base_tube)
            assert np.min(available - yes) > -1.0e-9
            numerator = post @ yes
            denominator = post @ available
            # If the assigned support is numerically impossible the
            # conditional calculation is undefined. Keep the earlier fit.
            conditional = numerator / denominator if denominator >= 1.0e-20 else 1.0
            d[str(nodes)] = dict(
                count=float(numerator),
                mean=float(post @ h[:, 0]),
                distinct=float(post @ present.sum(1)),
                support=float(denominator),
                conditional=float(conditional),
            )
        d["gain"] = float(
            np.log(np.maximum(1.0e-300, remaining + a * S)).sum()
            - np.log(np.maximum(1.0e-300, remaining + a * null)).sum()
        )
        ref["choices"][label] = d
    ref["cpu"] = process_time() - start
    return ref
