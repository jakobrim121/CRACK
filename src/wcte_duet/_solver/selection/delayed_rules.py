"""Fixed optical checks for residual activity near the inferred proton stop."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def tests(t):
    if not t:
        return {}
    result = {}
    for name, x in t["tests"].items():
        odds = np.log(19.0)
        signif = x["delta"] > x["scan"] + odds
        held = x["outside"] > odds
        active = x["modules"] >= 3 and x["dominance"] < 0.5
        seen = x["sites"] >= minimum_pmts()
        independent = signif and held and active
        late = x["distance"] >= 0
        unique = x["advanced"] > odds
        sharp = x["local"] > odds
        support = x["child"] >= minimum_pmts()
        out = dict(
            odds=signif,
            held=signif and held,
            pulse=independent,
            source=independent and seen,
            projected=independent and late,
            extra=independent and late and unique,
            compact=independent and sharp,
            localized=independent and unique and sharp,
            terminal=independent and unique and late and seen,
            above=independent and support,
            weak=active and x["delta"] > x["scan"] and x["outside"] > 0.0,
            positive=active and x["delta"] > odds and x["outside"] > 0.0,
            shared=active and seen and x["outside"] > 0.0,
        )
        result.update({name + "_" + k: bool(v) for k, v in out.items()})
    return result
