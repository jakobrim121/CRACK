"""Optional WCTE hadron view. Reuse the fitted optical source state before the final reporting steps.
The ordinary complete fit remains available. One serial event at a time, just like the base solver.
"""

import numpy as np


def paths_for(r):
    from ..optics.reviews.replace_prompt_pulse import direct_paths

    return {**r.get("_wall_direct_geometry", {}), **direct_paths(r)}


def topology(r, at, fit):
    """Relate reported columns to pre-subdivision physical sources via common assigned charge."""
    from ..optics.reviews.observable_electron_turns import electron_fields
    from ..optics.model.bridge_soft_mesh.source import trajectory

    if "_template" not in r or "_rates" not in r:
        return {}
    groups = r.get("_kept", r["_template"].core_groups)
    old = r["fractions"]["prompt"][at, 1:]
    if len(groups) != old.shape[1] or not groups:
        return {}
    paths = paths_for(r)
    e = {int(c) for _, cs, _ in electron_fields(r) for c in cs}
    for cs, site in r.get("_shower_sites", []):
        e.update(int(c) for c in cs)
    for c, (kind, _) in paths.items():
        if kind == "electron":
            e.add(c)
    kinds = []
    entry = []
    for j, g in enumerate(groups):
        had = [c for c in g if c in paths and paths[c][0] in ("pion", "proton")]
        kinds.append("h" if had else "e" if set(g) & e else "?")
        for c in had:
            _, x = paths[c]
            x = np.asarray(x)
            if x.shape != (12,):
                continue
            if abs(x[2] + 1.348763) < 0.001 and np.linalg.norm(x[:2]) <= 0.078:
                P, U = trajectory(x, np.array([0.0, 1.0]))[:2]
                entry.append(
                    dict(
                        group=j, length_cm=float(100 * x[9] * x[10]), end_cm=(P[-1] / 10.0).tolist()
                    )
                )
    w = np.minimum(fit["charges"], 2.0)
    f = fit["fractions"][:, 1:]
    overlap = np.einsum("i,ijk->jk", w, np.minimum(old[:, :, None], f[:, None, :]))
    k = overlap.argmax(axis=0)
    match = overlap.max(0) / np.maximum(1.0e-20, w @ f)
    types = [kinds[j] if z > 0.5 else "?" for j, z in zip(k, match)]
    primary = None
    endpoint = None
    for a in entry:
        j = a["group"]
        col = int(np.argmax(overlap[j]))
        if k[col] == j and match[col] > 0.5 and overlap[j, col] > 0.5 * (w @ old[:, j]):
            primary = col + 1
            endpoint = a
            break
    return dict(assigned=types, beam=primary, entry=endpoint, overlap=match.tolist(), groups=kinds)
