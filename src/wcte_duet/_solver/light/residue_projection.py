"""Separate a resolved hadron from an optical pedestal due to conversions.
Use the unallocated part of the profiled shower only, to conserve observed PE.
"""

from wcte_duet.settings import minimum_pmts
from ..tracks.pair_projection import flags as original
from ..views.network_view import select
from ..views.bracket_view import split
from .pedestal_light import policies as pedestal
from ..sharing.secondary_yield import policies as reference


def flags(s, u, c, r, info):
    a = reference(s, c)
    d = pedestal(s, u, c)
    base = original(s, u, c, r, info)
    thin = d["thinY"]
    weak = d["weakY"]
    eligible = a["absoluteS"]
    liberal = a["guardS"]
    use = bool(info and info["score"] > 0.0 and info["min_area"] >= minimum_pmts())
    out = {name: base[name] for name in ("haloP", "containedP", "commonP", "brightP")}
    if r:
        assert (
            r["j"] == s["j"]
            and abs(r["signal"] - u["signal"]) < 1.0e-8
            and abs(r["grey"] - u["grey"]) < 1.0e-8
        )
    for field, label in [("unexplained", "halo"), ("without", "full"), ("difference", "diff")]:
        # Replace the grey estimate only if a shower passes the likelihood test.
        residue = r[field] if use else u["grey"]
        fit = use and r["smooth"] > 0.5
        narrow = use and r["peak_core"] > 0.5
        twin = use and r["major"] > 0.5
        physical = use and 0.5 < info["scale"] < 2.0
        signal = u["signal"] > residue
        t = thin or (use and eligible and signal)
        w = liberal and 1.0 > residue
        out.update(
            {
                label + "M": t and not fit,
                label + "coreM": t and not narrow,
                label + "tightM": t and not (fit and twin),
                label + "weakM": w and not fit,
                label + "openM": w and not (physical and fit),
                label + "bothM": (thin or (use and liberal and signal)) and not fit,
            }
        )
    # Protect direct links to the beam, then compare with an explicit
    # conversion veto or retaining only links that outshine the local halo.
    joined = s["immediate"]
    core = use and r["smooth"] > 0.5
    narrow = use and r["peak_core"] > 0.5
    firm = use and 0.5 < info["scale"] < 2.0 and core
    good = joined and (s["h"] > s["e"] or s["coherence"] > s["around"])
    out.update(
        immediateM=(joined or weak) and not core,
        chainM=(s["path"] or weak) and not firm,
        linkM=(joined and not narrow) or out["containedP"],
        reachM=good or out["haloP"],
        bridgeM=good or out["containedP"],
        protectM=joined or out["containedP"],
        directM=joined or (liberal and not core),
        guardM=liberal and not firm,
        waterM=joined or (s["from_X"] and not core),
        visibleM=not firm,
        unvetoedM=not core,
        preserveM=not (core and not joined),
        anchorM=(weak or good) and not core,
        observedM=joined or out["haloP"],
        doubleM=(weak or thin) and not core,
    )
    return out


def project(F, b, fields, first, records, info, mode):
    d = {
        s["j"]: flags(s, u, c, r, info)[mode]
        for (s, u, c), r in zip(fields, records if info else [None] * len(fields), strict=True)
    }
    U, j = select(F, b, d)
    if first is not None:
        U = split(U, j, first)
    return U, j
