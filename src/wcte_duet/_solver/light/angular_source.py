"""Conditional source-shape check using the measured secondary charge field.
Compare an annular density with a diffuse or compact axial lobe. Neither particle
species nor a new physical interaction is determined by this score alone.
"""

import numpy as np
from ..beam.beam_kink import water
from ..beam.beam_profile import profile


def unit(x):
    return x / np.maximum(1.0e-18, np.linalg.norm(x, axis=-1, keepdims=True))


def compare(Z, ids, q, col, particle):
    pos, norm, rev, _, _, _ = water(particle)
    local = rev[ids]
    assert np.min(local) >= 0
    w = np.bincount(local, weights=np.minimum(2.0, q) * col, minlength=len(pos))
    total = w.sum()
    if total < 1.0:
        return None
    sel = w > 1.0e-10
    w = w[sel]
    amax = np.arccos(1.0 / 1.344)
    best = [-np.inf, -np.inf, -np.inf]
    fit = None
    loc = None
    for vertex in Z:
        delta = pos - vertex
        D = np.maximum(1.0, np.linalg.norm(delta, axis=1))
        r = delta / D[:, None]
        accept = np.maximum(0.0, -np.einsum("ij,ij->i", r, norm)) / D**2
        if accept.sum() <= 0:
            continue
        # Normalize an isotropic flux for solid angle and facing. Blurring
        # includes photosensor radius and a small optical angular spread.
        accept /= accept.sum()
        blur = 0.020**2 + (1.925**2 + 2.0**2) / D**2

        def score(kernel):
            f = kernel * accept[None, :]
            t = f.sum(1, keepdims=True)
            g = f[:, sel] / np.maximum(1.0e-25, t)
            # Compare with unstructured detector light. Marginalize the same
            # indirect component in both models using a quadrature in its fraction.
            mix = np.sin((np.arange(6) + 0.5) * np.pi / 12.0) ** 2
            ell = (
                np.log(
                    np.maximum(
                        1.0e-25,
                        (1.0 - mix[:, None, None]) * g[None, :, :] + mix[:, None, None] / len(pos),
                    )
                )
                @ w
            )
            return np.logaddexp.reduce(ell, axis=0) - np.log(len(mix))

        u = r[sel]
        p = w / w.sum()
        c = p @ u
        h = unit(c)
        # The least-squares plane through ray directions is a cone in three
        # dimensions. Include the mean direction for a partially filled annulus.
        cov = ((u - c).T * p) @ (u - c)
        v = np.linalg.eigh(cov)[1][:, 0]
        if v @ h < 0:
            v = -v
        axes = unit(np.stack([h, h + v, v]))
        cos = axes @ r.T
        opening = np.arccos(np.clip(cos, -1.0, 1.0))
        hit = opening[:, sel]

        # Resist isolated outlying rays with a weighted median radial angle.
        def quantile(table, t):
            ix = np.argsort(table, axis=1)
            j = (p[ix].cumsum(1) < t).sum(1)
            return table[
                np.arange(len(table)), ix[np.arange(len(table)), np.minimum(j, len(p) - 1)]
            ]

        theta = quantile(hit, 0.50)
        width = 0.5 * (quantile(hit, 0.84) - quantile(hit, 0.16))
        # A projected finite direct track lies inside the water Cherenkov angle.
        # Keep widths from a thin annulus to a uniformly filled cone.
        th = np.clip(theta, 0.01, amax)
        sigma = np.clip(width, 0.0, np.minimum(th / np.sqrt(3.0), np.maximum(0.0, amax - th)))
        V = sigma[:, None] ** 2 + blur
        direct = np.exp(-0.5 * (opening - th[:, None]) ** 2 / V) / np.sqrt(V)
        ll = score(direct)
        ib = int(np.argmax(ll))
        if ll[ib] > best[0]:
            best[0] = float(ll[ib])
            fit = dict(
                center_cm=float(vertex[2]),
                radius_deg=float(np.rad2deg(th[ib])),
                width_deg=float(np.rad2deg(sigma[ib])),
                axis=ib,
                resultant=float(np.linalg.norm(c)),
            )
        # Axisymmetric exponential lobe on the sphere. The approximate
        # concentration estimate is checked together with its two neighbours.
        rho = min(0.999, float(np.linalg.norm(c)))
        k = rho * (3.0 - rho * rho) / (1.0 - rho * rho)
        kap = np.array([0.0, k * 0.5, k, 2 * k])[:, None]
        lobe = np.exp(kap * (cos[0] - 1.0))
        vals = score(lobe)
        if vals.max() > best[1]:
            best[1] = float(vals.max())
            loc = float(vertex[2])
        # A broad annulus with the high-beta opening, including radiation at
        # angles outside the direct envelope. There is no fitted particle ID.
        spread = np.maximum(0.02, np.sqrt(((hit - amax) ** 2) @ p))
        var = spread[:, None] ** 2 + blur
        halo = np.exp(-0.5 * (opening - amax) ** 2 / var) / np.sqrt(var)
        best[2] = max(best[2], float(score(halo).max()))
    if fit is None:
        return None
    penalty = np.log(max(1.0, total))
    return dict(
        **fit,
        weight=float(total),
        lobe_cm=loc,
        lobe=float(2.0 * (best[0] - best[1]) - penalty),
        halo=float(2.0 * (best[0] - best[2]) - penalty),
    )


def evidence(ids, q, F, tag, beam, meta):
    if tag is None or not tag or beam == "muon" or F.shape[1] < 3:
        return []
    # The incoming beam axis and fitted visible extent constrain the common
    # vertex. If available, also use the physical fitted end in beam coordinates.
    p = profile(ids, q, F[:, [0, tag]], beam)
    L = p[1][0]
    Z = [[0.0, 0.0, z] for z in np.unique(np.clip([L - 8, L, L + 8], 0.0, 288.0))]
    if meta.get("entry") and meta.get("physical") == meta.get("beam_before"):
        p = meta["entry"].get("end_cm")
        if p is not None and len(p) == 3:
            Z.append([p[0], p[1], p[2] + 134.8763])
    lab = meta.get("labels", [])
    prior = meta.get("marker", {}).get("prior", [])
    keep = [j for j, g in enumerate(lab, 1) if g != "e" or j == meta.get("beam_before")]
    identifiable = len(keep) == F.shape[1] - 1 and len(lab) == len(prior)
    rows = []
    for j in range(1, F.shape[1]):
        if j == tag:
            continue
        u = compare(Z, ids, q, F[:, j], beam)
        if u is None:
            continue
        orig = keep[j - 1] - 1 if identifiable else None
        rows.append(
            dict(
                column=j,
                prior=prior[orig] if identifiable else "-",
                label=lab[orig] if identifiable else "-",
                **u,
            )
        )
    return rows
