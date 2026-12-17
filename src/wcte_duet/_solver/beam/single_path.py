"""Can two existing charge groups be explained by the same unbroken beam?
Evaluate a candidate boundary using the full measured charge and occupancy.
Use both sides of the candidate's aperture, not a count inferred from truth.
"""

import numpy as np
from ..tracks.ordered_scatter import measure as profile, GAIN, DSP
from .continuous_test import evaluate, review
from ..tracks.pulse_kink import fit
from ..light.pulse_law import Receivers
from ..views.network_view import neighbors

PITCH = 7.9883


def inspect(first, other, **p):
    combined = first + other
    q = p["q"]

    w = np.minimum(2.0, q)
    beam = p["beam"]
    # Use the same geometric fit for the conditional response and a separate
    # charge/occupancy likelihood. The latter uses every PMT including zeroes.
    conditional = dict(p, root=p["root"].copy())
    s, a = evaluate(**conditional)
    r = review(s, a, w, combined, first, other)
    unit = [r[k] for k in ("shape", "left", "right")]
    if min(unit) < 0.5 or r["ambient"] > 0.35:
        return r, None
    # Propagate the residual response of a pre-existing boundary into the
    # two azimuthal lobes, measuring both overlap and the shadow on the
    # opposite side. This uses the anticipated split location.
    delta = p["v0"][3]
    f = p["v0"][2]
    Y = p["Y"]
    M = p["M"]
    K = neighbors(beam)
    depth = r["at_depth"]

    t = p["t"][:, 0]
    ix = np.searchsorted(t, depth)
    if not (0 < ix < len(t)):
        return r, None
    U = p["iv"]
    az = p["az"]
    raw = p["pool"](q)
    unassigned = np.maximum(0.0, raw / GAIN - Y)
    noise = 0.9 * (K @ unassigned) + 0.1 * unassigned.mean() + 0.003
    # Difference in potential light when an angular impulse at this
    # boundary displaces the two faces. A local Gaussian expansion with
    # nuisance modes for common intensity, diffuse light and opening.
    weight = M * (1.0 - p["v0"][4])
    G = weight * f * delta * U
    F = weight * f.sum(0)
    mu = F + M * p["v0"][4] / len(raw) + noise
    Z = np.column_stack((0.15 * F, 0.3 * noise, 0.03 * G.sum(0), 0.03 * ((t / p["L"] - 0.5) @ G)))
    D = (G[ix:] * (1.0 + p["a"][ix:] * (t[ix:] - depth)[:, None])).sum(0)[:, None] * az
    sd = r["at_scale"]
    # Contrast the measured response to an impulse with the smoothed
    # trajectory after profiling all the water kicks. The prior regularizes
    # directions in which the true kick and a smooth path are equivalent.
    V = p["A"].T @ G + p["B"].T @ (G * p["a"])
    N = (V.T[:, :, None] * az[:, None, :]).reshape(len(F), -1) * p["sc"][:-2]
    W = np.column_stack([N, Z])
    law = Receivers(raw)
    y, z = law.pulse(mu)
    g, q0 = law.occupancy(mu)
    prior = np.r_[p["h0"][:-2], 0.0, 0.0, 0.0, 0.0]

    def posterior(res, inv, key):
        T = np.eye(W.shape[1]) + (W.T * inv) @ W
        H = (W.T * inv) @ D
        J = np.linalg.solve(T, H)
        info = D.T @ (inv[:, None] * D) - H.T @ J
        h = D.T @ res - J.T @ (W.T @ res - prior)
        B = np.eye(2) + info * sd**2
        mean = np.linalg.solve(B, h * sd) * sd
        l = 0.5 * (h @ mean) - np.log(np.linalg.cholesky(B).diagonal()).sum()
        r.update({key + "_evidence": l, key + "_angle": np.degrees(np.linalg.norm(mean))})
        return mean

    m = posterior(z, 1.0 / (DSP * mu), "light")
    quiet, _ = law.quiet(mu)
    # Fisher information of a Bernoulli response with P(no hit)=e^quiet.
    gm = law.quiet(mu)[1]
    u = posterior(q0, np.exp(quiet) * gm * gm / np.maximum(1.0e-14, -np.expm1(quiet)), "area")
    r.update(
        support=min(np.minimum(1.0, p["pool"](q * j / GAIN)).sum() for j in (first, other)),
        parallel=m @ u / max(1.0e-12, np.linalg.norm(m) * np.linalg.norm(u)),
        sag=np.linalg.norm(m) * min(depth, p["L"] - depth),
        transverse=min(depth, p["L"] - depth) * np.sin(np.radians(r["at_opening"])),
    )
    # Profile a distinct charged kick across all possible depths.
    test, Y = fit(**p)
    for k0, x in test.items():
        r["all_" + k0] = x
    if Y is not None:
        x = Y[:, 0]

        def overlap(x, y):
            return 2.0 * w @ np.minimum(x, y) / max(0.01, w @ (x + y))

        r["fitq"] = min(overlap(first, x), overlap(other, combined - x))
        r["gap"] = abs(test["depth"] - depth)
    return r, None


def measure(Z, beam, times, F, b):
    if not b or beam == "muon" or F.shape[1] < 3 or F.shape[1] > 5:
        return
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    w = np.minimum(q, 2.0)
    if len(np.unique(ids)) != len(q):
        return
    rows = []
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        first = F[:, b]
        other = F[:, j]
        x = first + other
        if min(w @ first, w @ other) < 8.0 or w @ x < 55.0:
            continue
        h = dict(g, fractions=np.column_stack((1.0 - x, x)))

        def check(**opts):
            return inspect(first, other, **opts)

        result = profile(dict(groups=h, beam_column=1), beam, times, investigate=check)
        if not result:
            continue
        r, _ = result
        rows.append(dict(r, j=j, tag=b, groups=F.shape[1] - 1))
    if rows:
        return dict(tag=b, rows=rows), None
