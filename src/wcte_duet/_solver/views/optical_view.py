"""Diagnostic vertex graph on the finite-track, speed-oriented reconstruction."""

import numpy as np
from .scatter_view import paths_for


def junction(X, U, V, pre, post):
    from ..optics.model.detector.wctering.likelihood.geometry import NORMALS, UPPER

    gap = 1000 * UPPER - NORMALS @ X
    if min(gap) < -1.0e-5:
        return

    def wall(d):
        dot = NORMALS @ np.atleast_2d(d).T
        return np.min(
            np.divide(
                np.maximum(gap, 0)[:, None],
                dot,
                out=np.full(dot.shape, np.inf),
                where=dot > 1.0e-10,
            ),
            axis=0,
        )

    def dist(u, o, alpha, beta):
        a = np.cross(u, np.eye(3)[np.argmin(abs(u))])
        a /= np.linalg.norm(a)
        ph = np.arange(64)[:, None] * (np.pi / 32.0)
        gens = np.cos(alpha) * u + np.sin(alpha) * (np.cos(ph) * a + np.sin(ph) * np.cross(u, a))
        return np.median(
            wall(gens) * np.abs(np.sin(np.arccos(np.clip(gens @ o, -1.0, 1.0)) - beta))
        )

    L = min(wall(U)[0], wall(V)[0])
    return dict(
        lever_mm=float(L),
        turn=float(np.degrees(np.arccos(np.clip(U @ V, -1.0, 1.0)))),
        axis=float(L * np.linalg.norm(U - V) / 79.8828611),
        cone=float(min(dist(U, V, pre, post), dist(V, U, post, pre)) / 79.8828611),
    )


def read_state(rows, j, at, fit):
    from ..optics.model.bridge_soft_mesh.source import trajectory
    from ..optics.model.bridge_soft_mesh.material import material

    r = rows[j]
    A = r["fractions"]["prompt"][at, 1:]
    B = fit["fractions"][:, 1:]
    w = np.minimum(fit["charges"], 2.0)
    if not A.shape[1] or not B.shape[1] or "_template" not in r:
        return {}
    groups = r.get("_kept", r["_template"].core_groups)
    if len(groups) != A.shape[1] or "_rates" not in r:
        return {}
    # A shower turn may be subdivided after its optical paths have been stored.
    links = np.einsum("i,ijk->jk", w, np.minimum(A[:, :, None], B[:, None, :]))
    assoc = links.argmax(0)
    overlap = links.max(0) / np.maximum(1.0e-20, w @ B)
    lookup = paths_for(r)
    known = {c for c, (kind, _) in lookup.items() if kind == "electron"}
    for g, _ in r.get("_electron_paths", []):
        known.update(g)
    for g, _ in r.get("_shower_sites", []):
        known.update(g)
    types = []
    tracks = []

    def opening(entry, L):
        energy = float(entry["energy_at"](L))
        beta2 = 1 - (entry["mass"] / (energy + entry["mass"])) ** 2
        c = 1.0 / (1.344 * np.sqrt(max(beta2, 1.0e-14)))
        return float(np.arccos(c)) if c < 1.0 else None

    for i, g in enumerate(groups):
        h = [int(c) for c in g if c in lookup and lookup[c][0] in ("pion", "proton")]
        types.append("h" if h else "e" if set(g) & known else "?")
        col = int(np.argmax(links[i]))
        if not h or i != assoc[col] or overlap[col] <= 0.5 or links[i, col] <= 0.5 * (w @ A[:, i]):
            continue
        for c in h:
            sp, path = lookup[c]
            x = np.asarray(path, dtype=float)
            if x.shape != (12,) or x[9] * x[10] <= 0.0:
                continue
            water = material(sp)
            R = 1000 * x[9]
            L = R * x[10]
            P, U = trajectory(x, np.array([0.0, 1.0]))[:2]
            tracks.append(
                dict(
                    column=col + 1,
                    index=c,
                    length=float(L),
                    P=P,
                    U=U,
                    above=bool(R >= water["margin_mm"]),
                    init=opening(water, R),
                    end=opening(water, max(R - L, 0.0)),
                )
            )
    labels = [types[i] if o > 0.5 else "?" for i, o in zip(assoc, overlap)]
    edges = []
    for a in tracks:
        for b in tracks:
            if (
                a["column"] == b["column"]
                or np.linalg.norm(a["P"][1] - b["P"][0]) > 0.1
                or not b["above"]
                or a["end"] is None
                or b["init"] is None
            ):
                continue
            z = junction(a["P"][1], a["U"][1], b["U"][0], a["end"], b["init"])
            if z:
                edges.append(dict(left=a["column"], right=b["column"], **z))
    return dict(labels=labels, edges=edges)


def view(F, meta, metric="cone", minimum=1.0, omit=True):
    """Return a second grouping. The incident track in the full fit stays separately accessible."""
    n = F.shape[1] - 1
    groups = list(range(n + 1))
    tag = meta["beam_before"]
    excluded = [j for j, t in enumerate(meta["labels"], 1) if omit and t == "e" and j != tag]
    for j in excluded:
        groups[j] = 0
    for e in meta["edges"]:
        if metric is None or e[metric] >= minimum:
            continue
        a = groups[e["left"]]
        b = groups[e["right"]]
        if not a or not b:
            continue
        groups = [a if g == b else g for g in groups]
    ids = list(dict.fromkeys(groups))
    A = np.column_stack([F[:, np.asarray(groups) == v].sum(1) for v in ids])
    return A, ids.index(groups[tag]) if tag else None
