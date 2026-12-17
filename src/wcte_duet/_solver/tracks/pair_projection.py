"""Compare the two-photon hypothesis with leaving the secondary as a track."""

from wcte_duet.settings import minimum_pmts
from ..light.pedestal_light import policies as halo
from ..sharing.secondary_yield import policies as reference
from ..views.network_view import select
from ..views.bracket_view import split


def flags(s, u, c, r, info):
    d = reference(s, c)
    y = halo(s, u, c)
    g = d["guardS"]
    x = d["absoluteS"]
    h = y["thinY"]
    w = y["weakY"]
    z = s["path"]
    one = pair = both = bright = comp = clear = joint = free = inner = direct = match = False
    if info:
        assert r["j"] == s["j"]
        # Positive likelihood gain after profiling two sources, or a single
        # photon when the second conversion could have escaped.
        pair = info["score"] > 0 and info["min_area"] >= minimum_pmts()
        free = info["unc"] > 0 and info["min_area"] >= minimum_pmts()
        both = pair and (0.8 < info["scale"] < 1.2)
        match = pair and (0.5 < info["scale"] < 2.0)
        one = r["one"] > 0.5
        bright = r["major"] > 0.5
        comp = r["smooth"] > 0.5
        clear = r["peak"] > 0.5
        joint = r["preshower"] > 0.5
        direct = r["direct"] > r["halo"]
        inner = info["grey_min"] > 0.0 and comp and bright
    return dict(
        massP=x and not (pair and bright),
        boundedP=x and not (both and bright),
        peakP=x and not (pair and clear),
        evenP=x and not (pair and joint),
        glowP=x and not (pair and comp),
        sharpP=x and not (pair and comp and bright),
        primaryP=x and not (pair and bright and not z),
        softP=x and not (free and comp),
        openP=x and not (one or (pair and bright)),
        closedP=x and not (one and pair and bright),
        firstP=h and not (pair and bright),
        stableP=h and not (match and clear),
        haloP=h and not (pair and comp),
        tightP=h and not (both and bright),
        faintP=h and not (pair and bright and not z),
        preserveP=(h or (g and not pair)) and not (pair and clear),
        oldP=g and not (pair and bright),
        brightP=w and not (pair and bright),
        containedP=w and not (match and comp),
        lineP=w and not (pair and clear),
        commonP=w and not (pair and comp and bright),
        relaxedP=(h or (x and not free)) and not (pair and comp and bright),
        otherP=(s["from_X"] or z) and not (pair and bright),
        localP=(x or g) and not (pair and bright),
        dualP=(h or w) and not (pair and bright),
        singleP=h and not (one and not z),
        exactP=h and not (pair and inner and direct),
    )


def project(F, b, fields, first, records, info, mode):
    d = {
        s["j"]: flags(s, u, c, r, info)[mode]
        for (s, u, c), r in zip(fields, records if info else [None] * len(fields), strict=True)
    }
    U, j = select(F, b, d)
    if first is not None:
        U = split(U, j, first)
    return U, j
