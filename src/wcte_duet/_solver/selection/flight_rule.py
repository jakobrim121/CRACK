"""Experimental interaction-in-flight readouts separate from reconstructed rings.
They consume only the measured result and the tagged incoming species.
"""

from wcte_duet.settings import minimum_pmts
from ..light.charge_excess import observed


def tests(beam, prior, m, blocked=False, light=None, profile=None):
    if beam not in ("pion", "proton"):
        return {}
    excess = (
        m["outer_sites"] >= minimum_pmts()
        and 2.0 * m["cap"] < m["mass"]
        and 2.0 * m["inc"] < m["total"]
    )
    absent = excess and not m["beam_tag"]
    base = prior or (beam == "proton" and excess)
    admit = excess and not blocked
    # Hypotheses where the bright beam traverses less than half its inferred
    # uninterrupted luminous path. The upper test uses the 84% path quantile.
    half = light and light["length"] < 0.5 * light["end"]
    short = light and light["upper"] < 0.5 * light["end"]
    early = profile and profile["best_cm"] < 0.5 * profile["null_cm"]

    def yes(a):
        return bool(base or (admit and (absent or a)))

    return dict(
        proton=bool(base),
        unseen=yes(False),
        half=yes(half),
        upper=yes(short),
        profile=yes(early),
        both=yes(half and early),
        unrestricted=bool(prior or excess),
    )


def from_fit(out, beam):
    """Call endpoint_readouts.fit_hits with diagnostics=True for path checks."""
    if beam not in ("pion", "proton"):
        return {}
    a = out["views"]["inclusive"]
    m = observed(a["groups"], a["beam_column"])
    prior = out["candidate"] is not None
    quick = tests(beam, prior, m)
    if beam == "proton" or prior or not quick["unrestricted"]:
        return quick
    from ..views.ranging_view import compare
    from ..tracks.scatter_selection import first_candidate

    W = out["diagnostics"]["base"]["baseline"]
    flag = first_candidate(W["geometry_q"], beam)
    blocked = bool(flag and flag["use_spacing"] and not flag["above_limit"])
    fit = compare(W, beam)
    profile = (
        dict(best_cm=fit["best"]["cm"], null_cm=fit["null"]["cm"])
        if fit and "best" in fit
        else None
    )
    return tests(beam, prior, m, blocked, fit and fit["simple"], profile)
