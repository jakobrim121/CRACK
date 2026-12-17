"""Optional direction at a fitted endpoint. No group or vertex gets moved."""

from wcte_duet.settings import minimum_pmts
from ..vertices.first_junction import distance_cm
import numpy as np


def proposals(rows, info, view):
    if not info or not rows:
        return {}
    out = {}
    for level in ("open", "calibrated", "local", "strong", "owned"):

        def keep(z):
            if z["pitch"] < 1.0 or z["gain"] <= z["scan"]:
                return False
            if level == "open":
                return True
            if z["sites"] < minimum_pmts():
                return False
            if level == "calibrated":
                return True
            if level == "local":
                return z["odds"] > 0
            if level == "strong":
                return z["odds"] > z["scan"]
            if level == "owned":
                return z["owned"] > 0.5

        pool = [v for v in rows if keep(v)]
        if not pool:
            continue
        for ranking in ("gain", "odds", "mass"):
            best = max(pool, key=lambda g: g[ranking])
            j = best["j"]
            out[view + "_" + level + "_" + ranking] = dict(
                source="secondary",
                view=view,
                columns=(None, j),
                vertex_cm=info["vertex"],
                port_distance_cm=distance_cm(info["vertex"]),
                incoming=info["incoming"],
                outgoing=best["axis"],
                angle_deg=best["angle"],
                pitch_ratio=best["pitch"],
                meets_spacing=True,
                to_wall_in_cm=best["wall"],
                theta_in_deg=info["opening"],
                theta_out_deg=best["opening"],
                quality=best["odds"],
                gain=best["gain"],
                expected=best["expected"],
                sites=best["sites"],
            )
    return out


def branches(measurements, readout, tests):
    if readout["first_vertex"] or not tests[1]:
        return {}
    Z = measurements["base"]
    W = Z["baseline"]

    F = W["groups"]["fractions"]
    out = {}
    for name in ("inclusive", "wide", "protected", "balanced", "profiled_count"):
        view = readout["views"][name]
        U = view["groups"]["fractions"]
        t = view["beam_column"]
        a = []
        for v in tests[0]:
            for j in range(1, U.shape[1]):
                if j != t and np.array_equal(F[:, v["j"]], U[:, j]):
                    a.append(dict(v, j=j))
                    break
        for p, r in proposals(a, tests[1], name).items():
            r["columns"] = (t, r["columns"][1])
            out[p] = r
    return out


def apply_stage(result, sp) -> None:
    from ..vertices.endpoint_rays import proposal

    data = result["diagnostics"]
    options = {}
    if not result["first_vertex"] and result["candidate"]:
        tests = proposal(data["base"], sp)
        options = branches(data, result, tests)
        data["secondary_axes"] = tests
    result["endpoint_turn"] = options.get("protected_calibrated_gain")
    result["extended_vertex"] = result["first_vertex"] or result["endpoint_turn"]
