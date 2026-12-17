"""Fixed timing contrasts. Do not promote delayed captures as interactions."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def choices(note):
    if not note:
        return {}
    cuts = {}
    odds = np.log(19.0)
    limit = odds + np.log(15.0)
    # Positive separation must be supported on several independent modules.
    for name in ("broad", "narrow"):
        z = note[name]
        early = z["time_adv"] > 0.0 and z["ahead"] > 0.0
        possible = z["score"] > limit and early and z["strength"] > limit
        held = z["held"] > odds and possible
        visible = note["area"] >= minimum_pmts()
        extra = note["charge"] > 0.5 * note["observed"]
        clear = z["bias"] < -0.55 and abs(z["cut_bias"]) < abs(z["bias"])
        compatible = z["cut_width"] < z["scatter"] + abs(z["bias"])
        cfg = dict(
            sphere=possible,
            held=held,
            early=held and clear,
            visible=held and visible,
            clear=held and clear and visible and compatible,
            large=held and extra,
            intense=held and clear and extra,
            lead=held and z["early"] > 2.0,
            before=held and z["time_adv"] > 1.0 and z["early"] > 2.0,
            spread=held
            and note["anchor"] >= minimum_pmts()
            and note["agreement"] < minimum_pmts()
            and clear,
            retained=held and clear and note["delta"] > 0.0,
            clean=held and extra and z["early"] > 2.0,
            prompt=held and z["bias"] < -1.0,
            gross=held and z["bias"] < -1.0 and z["time_adv"] > 1.0,
        )
        for k, v in cfg.items():
            cuts[name + "_" + k] = bool(v)
    return cuts
