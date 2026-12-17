"""Prompt return fields from individual measured times and receiving directions.
Use the full surveyed exposure, including empty channels, and the same grey
photons to compare delayed, local and diffuse emission. No truth input.
"""

from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from ..beam.beam_kink import water
from ..views.radiance_view import cap, PORT, GAIN
from ..ring_geometry import N, H

V = 1.388 / 29.9792458
DT = 0.25


@lru_cache(1)
def surfaces():
    p, n, rev, *_ = water("proton")
    # rows index emitting surfaces and columns index receiving sensors.
    # Work one contiguous block at a time to keep worker RAM below 3 GB.
    num = len(p)
    delay = np.zeros((num, num), np.float32)
    mod = np.empty(num, int)
    mod[rev[rev >= 0]] = np.flatnonzero(rev >= 0) // 100
    plane = N[np.argmin(H[None, :] - (p + PORT) @ N.T, axis=1)]
    source = p / np.maximum(0.01, np.linalg.norm(p, axis=1))[:, None]
    mirror = source - 2.0 * plane * (plane * source).sum(1)[:, None]
    kernels = []
    for label in ("diffuse", "facet", "near"):
        K = np.zeros_like(delay)
        for k in range(0, num, 96):
            r = slice(k, k + 96)
            diff = p[None, :, :] - p[r, None, :]
            gap = np.linalg.norm(diff, axis=2)
            u = diff / np.maximum(0.01, gap[:, :, None])
            delay[r] = gap * V
            recv = cap(-(u * n[None, :, :]).sum(2))
            if label == "near":
                weight = recv * np.exp(-0.5 * (gap / 22.0) ** 2)
                weight[gap < 0.01] = 0.0
            else:
                if label == "diffuse":
                    emit = np.maximum(0.0, (n[r, None, :] * u).sum(2))
                else:
                    # A finite source patch and the curved pressure window
                    # spread the reflected direction about a plane image.
                    chord = 2.0 * np.maximum(0.0, 1.0 - (mirror[r, None, :] * u).sum(2))
                    emit = np.exp(-0.5 * chord / 0.30**2)
                weight = emit * recv / (gap * gap + 15.0**2)
                weight[mod[r, None] == mod[None, :]] = 0.0
            K[r] = weight / np.maximum(1.0e-18, weight.sum(1))[:, None]
        if label == "near":
            kernels.append((K, None))
            continue
        # Tabulate the delay spectrum into quiet and occupied channels alike.
        ib = np.rint(delay / DT).astype(int)
        nb = ib.max() + 1
        bins = np.bincount(
            (ib + np.arange(num)[:, None] * nb).ravel(), weights=K.ravel(), minlength=num * nb
        ).reshape(num, nb)
        assert np.allclose(bins.sum(1), 1.0, rtol=0.00002)
        kernels.append((K, bins))
    return delay, kernels


def weights(X, y):
    # Profile nonnegative total counts of each source class. Fixed half-count
    # regularization keeps the mixture identifiable in near-empty gates.
    a = np.full(X.shape[1], (y.sum() + 0.5 * X.shape[1]) / X.shape[1])
    for _ in range(24):
        v = X * a
        p = v / np.maximum(1.0e-40, v.sum(1)[:, None])
        b = y @ p + 0.5
        if np.max(abs(a - b)) < 1.0e-4:
            break
        a = b
    v = X * a
    return a, v / np.maximum(1.0e-40, v.sum(1)[:, None])


def gauss(offset, scale):
    return np.exp(-0.5 * (offset / scale) ** 2) / (scale * np.sqrt(2.0 * np.pi))


def measure(Z, beam, times):
    if beam not in ("pion", "proton") or not Z["beam_column"]:
        return
    b = Z["beam_column"]
    g = Z["groups"]
    F = g["fractions"]
    ids = g["pmt_ids"]
    q = g["charges"]
    w = np.minimum(2.0, q)
    B = F[:, b]
    G = F[:, 0]
    grey = w * G
    if grey.sum() < 1.0 or w @ B < 1.0:
        return
    pos, norm, rev, *_ = water(beam)
    ix = rev[ids]
    t = np.asarray(times)[g["input_indices"]].astype(float)
    assert ix.min() >= 0 and np.isfinite(t).all()
    target = np.flatnonzero(G > 1.0e-9)
    if not len(target):
        return
    # Reconstruct a gate from measured timestamps if the actual edges are
    # not exposed by the upstream readout. Include the entire observed span.
    mid = 0.5 * (t.min() + t.max())
    t = t - mid
    hi = max(7.5, 0.5 * np.ptp(t))
    lo = -hi
    # Pulse jitter for measured time as both input and output. Add a surface
    # term equal to the light crossing time of the effective emitting patch.
    jitter = (1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355**2
    var = jitter[None, :] + jitter[target, None] + (15.0 * V) ** 2
    sigma = np.sqrt(var)
    avg = np.sqrt(jitter + np.median(jitter) + (15.0 * V) ** 2)
    delay, K = surfaces()
    j = ix[target]
    lag = delay[ix[:, None], j].T.astype(float)
    delta = t[target, None] - t[None, :]
    signal = np.column_stack((w * B, w * (1.0 - B)))
    uncapped = np.column_stack((q * B, q * (1.0 - B))) / GAIN
    y = grey[target]
    out = []
    names = []
    info = {}
    # Diffuse control and delayed homogeneous timing. Same-pulse self
    # illumination is forbidden for every field other than uniform noise.
    # Approximate receiving jitter by the median for normalization, including
    # unlit channels. All channels use measured jitter when scoring a pulse.
    direct_gate = ndtr((hi - t) / avg) - ndtr((lo - t) / avg)
    permitted = ids[target, None] != ids[None, :]
    span = hi - lo
    uniform = np.full(len(j), 1.0 / (len(pos) * span))
    w0 = grey / max(1.0e-14, grey @ direct_gate)
    time = gauss(delta, sigma) * permitted
    predicted = (time @ w0) / len(pos)
    local = K[2][0][ix[:, None], j].T
    ordinary = (local * time) @ w0
    # Near-simultaneous direct light under a common origin. Set time relative
    # to the incident vertex when present, otherwise relative to the port.
    edge = Z.get("candidate") or Z.get("first_vertex")
    center = np.asarray(edge["vertex_cm"]) - PORT if edge else np.zeros(3)
    tof = V * np.linalg.norm(pos[ix] - center, axis=1)
    pulse = gauss(delta - tof[target, None] + tof[None, :], sigma) * permitted
    # The neighbouring direct field shifts little over the gate. Approximate
    # its integrated exposure by the local no-shift acceptance.
    outside = w * np.maximum(0.0, 1.0 - B)
    short = (local * pulse) @ (outside / max(1.0e-14, outside @ direct_gate))
    background = np.column_stack((uniform, predicted, ordinary, short))
    densities = []
    masses = []
    for key, (kernel, bins) in zip(("diffuse", "facet"), K[:2]):
        dt = t[:, None] + np.arange(bins.shape[1])[None, :] * DT
        gate = ndtr((hi - dt) / avg[:, None]) - ndtr((lo - dt) / avg[:, None])
        mass = (gate * bins[ix]).sum(1)
        field = gauss(delta - lag, sigma) * kernel[ix[:, None], j].T
        densities.append(field)
        masses.append(mass)
    for mode, source, channels in [
        ("diffuse", signal, [0]),
        ("facet", signal, [1]),
        ("both", signal, [0, 1]),
        ("energy", uncapped, [0, 1]),
        ("assigned", np.column_stack((q * B, q * np.maximum(0.0, 1.0 - G - B))) / GAIN, [0, 1]),
    ]:
        echo = np.stack([densities[k] @ source for k in channels], axis=1)
        mass = np.array([masses[k] @ source.sum(1) for k in channels])
        rate = echo.sum(2) / np.maximum(1.0e-12, mass)
        X = np.column_stack([rate, background])
        a, p = weights(X, y)
        f = echo[:, :, 0] / np.maximum(1.0e-20, echo.sum(2))
        own = (p[:, : len(channels)] * f).sum(1)
        potential = p[:, : len(channels)].sum(1)
        t0 = (a[: len(channels)] / np.maximum(1.0e-10, mass)).sum()
        # A second estimate limits the fraction of light returning through
        # a single bounce. The ungated source scale is measured here.
        bounded = np.minimum(1.0, 0.25 / max(1.0e-8, t0))
        limited = own * bounded / np.maximum(1.0e-15, 1.0 - potential + potential * bounded)
        total = np.zeros((len(q), 2))
        total[target, 0] = own
        total[target, 1] = limited
        out.extend(total.T)
        names.extend([mode, mode + "_limited"])
        info[mode] = dict(
            hits=float(y @ own),
            potential=float(y @ potential),
            albedo=float(t0),
            scale=float(bounded),
            prior=a.tolist(),
        )
    x = np.array(out).T
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1.0 + 1.0e-7
    return dict(
        modes=names,
        fit=info,
        exposed=int(len(j)),
        grey=float(y.sum()),
        beam=float(w @ B),
        total=float(w.sum()),
    ), np.minimum(1.0, x)
