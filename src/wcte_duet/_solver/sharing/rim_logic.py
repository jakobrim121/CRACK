"""Grouping rule for fitted, connected finite trajectories in the search stage."""

import numpy as np
from collections import Counter

HISTORY = Counter()


def group_sections(paths, support, parts):
    from ..optics.counting import track_counting
    from ..optics.model.bridge_soft_mesh.source import trajectory
    from ..optics.model.bridge_soft_mesh.material import material
    from .rim_fit import rim

    rules = track_counting.get()
    active = {j for j, value in enumerate(support) if value >= min(10.0, rules.min_track_pmts)}
    groups = []

    def cone(sp, L):
        w = material(sp)
        ke = w["energy_at"](max(0.0, L))
        beta2 = 1 - (w["mass"] / (ke + w["mass"])) ** 2
        c = 1.0 / (1.344 * np.sqrt(max(1.0e-14, beta2)))
        return np.arccos(c) if c < 1 else None

    for j in sorted(active):
        merged = False
        if j - 1 in active:
            a, b = paths[j - 1], paths[j]
            P, U = trajectory(a, np.array([1.0]))[:2]
            original = merged = bool(U[0] @ b[3:6] >= rules.merge_cosine)
            if all(x in ("proton", "pion") for x in (parts[j - 1], parts[j])):
                left = cone(parts[j - 1], 1000.0 * a[9] * (1.0 - a[10]))
                right = cone(parts[j], 1000.0 * b[9])
                if left is not None and right is not None:
                    info = rim(P[0], U[0], b[3:6], left, right)
                    if info:
                        merged = not info["one_pitch"]
                        # A deflection above one pitch can still be consistent with
                        # multiple scattering along a single decelerating track.
                        from .rim_diffusion import consistent

                        if (
                            not merged
                            and parts[j - 1] == parts[j]
                            and consistent(
                                parts[j], a, b, left, right, np.deg2rad(info["angle_deg"])
                            )
                        ):
                            merged = True
                            HISTORY["smooth"] += 1
                        HISTORY["tested"] += 1
                        if original != merged:
                            HISTORY["merged" if merged else "split"] += 1
                        if 1000.0 * b[9] < material(parts[j])["margin_mm"]:
                            merged = True
                            HISTORY["under_margin"] += 1
        if merged:
            groups[-1] = (*groups[-1], j)
        else:
            groups.append((j,))
    return groups


def fit_hits(*args, **kw):
    from .rim_fit import fit_hits as fit
    from ..fit_scope import replace_attribute

    HISTORY.clear()
    if kw["incoming_particle"] == "muon":
        return fit(*args, **kw)
    from ..optics.reviews import observable_electron_turns

    def retain(ch, t):
        HISTORY["electron_review"] += 1
        return t

    from ..optics.reviews.lineage_support import use_geometry

    with use_geometry(), replace_attribute(observable_electron_turns, "partition", retain):
        out, detail, meta, base = fit(*args, **kw)
    detail["rims"]["data"] = dict(HISTORY)
    return out, detail, meta, base
