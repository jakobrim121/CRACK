"""Infer a secondary direction from light at a fitted termination.
The grouping and incident tag cannot change. Candidate axis locations depend
only on calibrated hits, the fitted vertex and material response.
"""

import numpy as np
from ..views.radiance_view import project, weighted, material, GAIN, PORT
from ..views.network_view import unit, neighbors
from ..beam.beam_kink import water
from ..ring_geometry import assess, N, H
from ..views.ranging_view import compare
from .endpoint_tangent import solve


def seeds(D, w):
    # Start from the centroid and the normal to the best plane of photon rays.
    mean = w @ D
    R = D - mean
    a = np.linalg.eigh((R.T * w) @ R)[1][:, 0]
    if a @ mean < 0.0:
        a = -a
    ctr = unit(mean)
    mid = unit(ctr + a)
    if np.linalg.norm(ctr) < 0.9 or np.linalg.norm(mid) < 0.9:
        return None
    axes = [ctr, mid, a]
    # Refit the plane robustly to downweight scattered light and showers.
    for _ in range(4):
        proj = D @ a
        c = w @ proj
        delta = np.arccos(proj.clip(-1.0, 1.0)) - np.arccos(np.clip(c, -1.0, 1.0))
        z = w / (1.0 + (delta / 0.10) ** 2)
        z /= z.sum()
        center = z @ D
        R = D - center
        a = np.linalg.eigh((R.T * z) @ R)[1][:, 0]
        if a @ center < 0.0:
            a = -a
    axes.append(a)
    x = unit(np.cross(a, np.eye(3)[np.argmin(abs(a))]))
    y = np.cross(a, x)
    for rad in (0.055, 0.14):
        for phi in np.arange(6) * (np.pi / 3.0):
            axes.append(a * np.cos(rad) + (x * np.cos(phi) + y * np.sin(phi)) * np.sin(rad))
    return np.array(axes)


def proposal(Z, beam):
    W = Z["baseline"]
    b = W["beam_column"]
    g = W["groups"]
    F = g["fractions"]
    z = Z.get("candidate")
    if beam == "muon" or not b or F.shape[1] < 3 or not z or z["source"] != "endpoint":
        return [], None
    vertex = np.array(z["vertex_cm"])
    v = vertex - PORT
    if (N @ vertex > H + 1.0e-6).any():
        return [], None
    pos, norm, rev, *_ = water(beam)
    i = rev[g["pmt_ids"]]
    n = len(pos)
    q = g["charges"]
    K = neighbors(beam)
    trials = compare(W, beam)
    top = trials["best"]
    yy = np.bincount(i, weights=q * F[:, b], minlength=n) / GAIN
    opt = solve(beam, yy, top["cm"], top["rg"])
    assert np.allclose(vertex, opt["xyz"], rtol=0.0, atol=1.0e-6)
    incoming = np.array(opt["tangent"])
    opening = np.clip(opt["opening"], 0.01, np.arccos(1 / 1.344))
    d = unit(pos - v)
    fm = np.zeros((n, len(F.T)))
    light = np.zeros_like(fm)
    np.add.at(fm, i, (q / GAIN)[:, None] * F)
    np.add.at(light, i, np.minimum(2.0, q)[:, None] * F)
    data = np.maximum(0.0, fm.sum(1) - fm[:, b])
    hit = data > 0
    report = []
    for s in Z["secondary_evidence"]:
        j = s["j"]
        seed = light[:, j]
        mask = seed > 1.0e-10
        if not mask.any():
            continue
        w = seed[mask] / seed[mask].sum()
        A = seeds(d[mask], w)
        if A is None:
            continue
        # Finite moving emitters at several start energies and lengths.
        fields = np.vstack([project(v, pos, norm, A, w, mask, sp) for sp in ("proton", "pion")])
        total = fields.sum(1)
        background = np.maximum(0.0, data - fm[:, j])
        null = 0.9 * (K @ background) + (0.1 * background.sum() + 1.0) / n
        scaled = fields[:, hit] / null[hit]
        strength = np.ones(len(total))
        for _ in range(6):
            r = scaled * strength[:, None]
            strength = np.clip((r / (1.0 + r)) @ data[hit] / np.maximum(1.0e-8, total), 0.8, 1.2)
        gain = np.log1p(strength[:, None] * scaled) @ data[hit] - strength * total
        # Contrast with a broad local source before trusting the measurement.
        fog = K @ fm[:, j]
        fog *= fm[:, j].sum() / max(1.0e-9, fog.sum())
        local = np.log1p(fog / null) @ data - fog.sum()
        ix = int(gain.argmax())
        axis = A[ix % len(A)]
        sp = "proton" if ix < 9 * len(A) else "pion"
        width = (ix // len(A)) % 3
        theta = material(sp)[2]
        angles = np.arccos((axis @ d[mask].T).clip(-1.0, 1.0))
        opt_angle = (
            theta[-1] if width == 2 else weighted(angles[None, :], w, [0.84, 0.975][width])[0]
        )
        opt_angle = np.clip(opt_angle, theta[0], theta[-1])
        ref = assess(
            vertex, incoming, axis, np.degrees(opening), np.degrees(opt_angle), disks=False
        )
        weight = fields[ix] * strength[ix]
        share = weight / (weight + null)
        sites = float(share @ (-np.expm1(-data)))
        report.append(
            dict(
                j=j,
                angle=ref["angle_deg"],
                pitch=ref["score"],
                wall=ref["L_in_cm"],
                opening=np.degrees(opt_angle),
                species=sp,
                axis=axis.tolist(),
                gain=gain[ix],
                odds=gain[ix] - local,
                scan=np.log(len(total)),
                expected=weight.sum(),
                observed=fm[:, j].sum(),
                mass=seed.sum(),
                sites=sites,
                owned=float(share @ seed / seed.sum()),
            )
        )
    return report, dict(
        vertex=vertex.tolist(),
        incoming=incoming.tolist(),
        opening=np.degrees(opening),
        cost=trials["cost"],
        deficit=trials["deficit"],
        spread=trials["spread"],
    )
