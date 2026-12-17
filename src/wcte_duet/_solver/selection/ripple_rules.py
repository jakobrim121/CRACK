"""Compare alternative pulse profiles for a ring supported by local PMT occupancy."""

from .tube_rules import options as occupancy
from .circle_rules import attach
import numpy as np


def options(r, F, b, Y, ids, active):
    prior = occupancy(r, F, b, Y, ids)
    out = {
        "ripple_" + k.removeprefix("tube_"): v
        for k, v in prior.items()
        if k in ("tube_offset", "tube_independent", "tube_core", "tube_signal", "tube_area")
    }
    t = np.log(19.0)
    ind = "tube_independent" in prior

    def good(name, cut=0.0):
        return r[name] > cut and r[name + "_held"] > 0.0

    sufficient = good("local", t) and r["local_pull"] > 1.645
    enough = (
        r["qualify"] > 0.95 and r["held_sites"] >= 6.0 and r["modules"] >= 4 and r["sectors"] >= 4
    )
    near = r["complete"] < 0.55 and r["deviation"] < 0.5 and abs(r["time"]) < 1.0 and r["rms"] < 2.0
    split = r["pitch"] >= 1.0 and r["overlap"] < 0.5 and r["fraction"] < 0.5 and r["kept"] > 0.5
    strong = r["gain"] > t + 2.0 * np.log(max(2.0, r["observed"])) and r["gain_held"] > t
    raw = r["pe_gain"] > t + 2.0 * np.log(max(2.0, r["pe_observed"])) and r["pe_gain_held"] > t
    opponents = ["gamma", "cloud", "straight", "tail"]
    area = all(good(k) for k in opponents)
    both = all(good("pe_" + k) for k in opponents) and area
    core = good("core", 0.0) and good("pe_core", 0.0)
    angular = good("cloud", t) and good("pe_cloud", t)
    precise = r["seed"] > np.sqrt(2.0 * t)
    common = active and enough and near and split and r["groups"] <= 2
    shape = common and sufficient and area
    hold = shape and raw and strong
    require = hold and both
    checks = dict(
        primary=active and ind,
        local=active and ind and sufficient,
        calibrated=active and ind and sufficient and precise,
        spatial=shape and raw,
        spatial_both=shape and both,
        contrast=hold,
        protected=require,
        verified=require and core,
        sharp=require and angular,
        preferred=hold and precise,
        em=shape and both and core,
        clear=common and good("local", t) and both and strong and raw,
        alone=common and both and raw and strong,
        thin=shape and raw and precise,
        multi=active and enough and near and split and sufficient and both and strong and raw,
        sparse=active and enough and near and split and sufficient and both and raw and precise,
        strong=active and ind and good("local", t) and core,
    )
    chosen = [k for k, v in checks.items() if v]
    if chosen:
        x = attach(F, b, Y[:, 2], ids)
        if x:
            for k in chosen:
                out["ripple_" + k] = x
    return out
