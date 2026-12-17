"""Conservative tests of an apparent split. Use one merge at most."""

import numpy as np


def decisions(r):
    if "light_evidence" not in r or "all_linear" not in r:
        return {}
    t = np.log(19.0)
    near = r["shape"] >= 0.75
    aligned = r["shape"] >= 0.85
    gain = 0.8 <= r["rate"] <= 1.2 and 0.8 <= r["all_amplitude"] <= 1.2
    level = min(r["at_weak"], 2.0) >= -2.0 and r["at_pull"] <= 2.0
    light = r["ambient"] <= 0.1 and max(r["excess"], r["deficit"]) < 2.0
    local = max(r["light_evidence"], r["area_evidence"])
    same = local < 0
    weak = local < t
    active = r.get("all_bf", r["all_linear"])
    ok = active < 0.0
    hard = active < -np.log(3.0)
    stable = active < t
    none = "all_bf" not in r
    credible = r["global_bf"] < t and r["drop"] < 0.0
    cover = r["global_bf"] < 0.0 and r["drop"] < 0.0
    site = r["local"] < 0.0 and r["at_drop"] < 0.0
    consistent = r["at_kink"] < 2.0 and r["at_loss"] < 1.0
    short = r["sag"] < 3.85 and r["transverse"] < 2.0 * 7.9883
    weakarm = r["sag"] < 1.925 and r["parallel"] < 0.5
    soft = light and gain and near and level
    strict = soft and aligned and cover and same and ok
    base = soft and same and ok
    safe = base and site and credible
    plain = near and light and ok
    checks = dict(
        raw=plain,
        stable=plain and same,
        base=base,
        safe=safe,
        strict=strict,
        union=soft and stable and same and credible,
        aperture=soft and stable and weak and short and consistent and credible,
        broad=soft and ok and weak and credible,
        flat=soft and ok and cover,
        local=soft and same and site and credible,
        agreement=base and credible,
        order=soft and active < 0 and site and weak,
        held=base and short,
        level=soft and stable and same and site,
        weak=base and weakarm,
        orbit=base and consistent and credible,
        stop=base and r["slow"] < 2.0 * 7.9883,
        charge=soft and ok and r["light_evidence"] < 0.0,
        area=soft and ok and r["area_evidence"] < 0.0,
        direct=soft and stable and same and consistent,
        zero=soft and none and same,
        dominant=soft and hard and same,
        axial=soft and ok and weakarm and weak,
        opposite=soft and ok and r["parallel"] < 0.0,
        stable_only=base and r["groups"] == 2,
        early=safe and r["at_depth"] < 0.5 * r["length"],
        certified=base and max(r["local"], r["drop"], r["corner"]) < 0.0,
    )
    rank = max(local, active, r["global_bf"], r["drop"]) - r["shape"]
    return {"unify_" + k: rank for k, y in checks.items() if y}
