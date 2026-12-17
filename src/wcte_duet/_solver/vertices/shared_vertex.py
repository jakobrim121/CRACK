"""Read supported incoming and outgoing hypotheses at a common vertex."""

from hashlib import sha256

import numpy as np
from ..tracks.path_duel import (
    tables,
    extent,
    PORT,
    M,
)
from ..ring_geometry import unit, N, H
from ..beam.follow_arm import basis as rotated, grid


def digest(u):
    return sha256(u.tobytes()).hexdigest()


def prongs(Z, beam):
    e = Z.get("first_vertex")
    if beam not in M or not e:
        return
    g = Z["groups"]
    b = Z["beam_column"]
    G = g["fractions"]
    if not b or G.shape[1] < 3:
        return
    x = np.asarray(e["vertex_cm"])
    if np.max(N @ x - H) > 0.001:
        return
    if e["source"] == "geometry":
        right = Z["baseline"]["geometry_q"]["groups"]["fractions"][:, e["right"]]
        pi, pf = np.deg2rad([e["theta_in_deg"], e["theta_out_deg"]])
        a = unit(e["incoming"])
        d = unit(e["outgoing"])
    else:
        r = Z["transport"]
        right = Z["hadron"]["groups"]["fractions"][:, e["hadron_columns"][1]]
        pi = pf = np.deg2rad(r["angle_deg"])
        a = unit(r["incoming"])
        d = unit(r["outgoing"])
    found = [j for j in range(1, G.shape[1]) if j != b and np.array_equal(G[:, j], right)]
    if len(found) != 1:
        return
    j = found[0]
    L = np.linalg.norm(x - PORT)
    if not 2.5 <= L or not 0.0 < min(pi, pf) or a[2] < 0.92:
        return
    options = sorted(grid(g, j, rotated(x, d), pf, beam))
    if not options:
        return
    cost, length, rg, quality, sp = options[0]
    if quality < 0.4:
        return
    # Look up the optical distance to threshold from the measured energy
    # margin. Extend the outgoing range but keep the fitted physical length.
    mass = M[beam]
    r, k, *_ = tables(mass)
    margin = np.interp(k[0] + 30.0, k, r)
    return dict(
        b=b,
        j=j,
        tag=digest(right),
        source=e["source"],
        L=L,
        rem=extent(pi, mass),
        s=length,
        daughter=rg + margin,
        margin=margin,
        quality=quality,
        op_in=pi,
        op_out=pf,
        u=a,
        z=d,
        vertex=x,
    )
