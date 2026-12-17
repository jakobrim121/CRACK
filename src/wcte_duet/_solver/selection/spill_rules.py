"""Challenge one previously accepted or discarded secondary. Preserve incident PE."""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .channel_rules import apply as apply


def cuts(r, s):
    c = np.log(19.0)

    def good(n):
        return r[n] > c and r[n + "_held"] > 0.0

    support = (
        good("strong")
        and r["sites"] >= minimum_pmts()
        and r["early"] >= minimum_pmts()
        and r["regions"] >= 4
    )
    sharp = min(r["purity"], r["covered"]) > 0.75
    plain = min(r["purity"], r["covered"]) > 0.5
    narrow = r["h_robust"] < 1.645 and r["h_missing"] < 2.0
    lost = r["e_robust"] > 1.645
    dark = r["e_missing"] > 2.0
    spill = r["s_missing"] > 2.0
    covered = r["wings"] > 0.0 and r["centre"] > 0.0
    visible = plain and support and narrow and good("cascade")
    candidate = visible and (good("freefit") or good("direct"))
    pressured = visible and min(r["cascade_pull"], r["budget_pull"]) > 1.645
    weak = visible and sharp
    local = r["free"] <= 0.5 and r["around"] <= 0.5
    reliable = s["h_move"] < 7.9883 and s["extent"] >= 7.9883
    keep = candidate and sharp and reliable
    close = good("freefit") and r["freefit_pull"] > 1.645
    trigger = visible and sharp and covered and reliable and pressured
    refuted = r["cascade"] < -c and r["freefit"] < -c and r["wings"] < 0.0 and r["centre"] < 0.0
    reject = (
        refuted
        and r["e_missing"] < 2.0
        and r["cascade_pull"] < -1.645
        and r["freefit_pull"] < -1.645
    )
    return dict(
        quiet=weak and lost,
        dark=weak and dark,
        wide=visible,
        core=weak,
        compact=candidate,
        secure=keep,
        cost=keep and local,
        concentrated=keep and covered,
        precise=keep and pressured,
        full=keep and pressured and close,
        soft=trigger and local,
        independent=trigger and close,
        early=trigger and (r["direct"] > 0.0 or r["freefit"] > 0.0),
        extended=trigger,
        diffuse=trigger and spill,
        elastic=weak and local and reliable and good("direct"),
        missing=pressured and lost,
        sharp=pressured and close and covered and reliable,
        envelope=pressured and sharp and good("freefit") and r["centre"] > 0.0,
        veto=reject,
        refute=refuted,
        quiet_veto=reject and not narrow,
        blur=reject and r["enrich"] > c,
        outside=reject and not s["linked"],
        absent=reject and not sharp,
        weak=reject and r["h_missing"] > 2.0,
    )


def propose(v, prong, F, b, W, beam):
    ref = {s["j"]: s for s in prong["rows"]}
    out = {}
    scores = {}
    for r in v["rows"]:
        j = r["j"]
        i = r["keep"]
        s = ref[j]
        if i:
            assert i != b and np.array_equal(W[:, j], F[:, i])
        else:
            assert (W[:, j] - F[:, 0]).max() < 1.0e-9
        for name, ok in cuts(r, s).items():
            if not ok or bool(i) != (
                name in ["veto", "refute", "quiet_veto", "blur", "outside", "absent", "weak"]
            ):
                continue
            modes = [name]
            if name in [
                "secure",
                "precise",
                "early",
                "independent",
                "extended",
                "sharp",
                "envelope",
                "cost",
            ]:
                if beam == s["material"]:
                    modes.append("same_" + name)
                if F.shape[1] == 2:
                    modes.append("one_" + name)
                if s["material"] == "pion":
                    modes.append("pion_" + name)
            score = (-1.0 if i else 1.0) * r["cascade"]
            for mode in modes:
                if scores.get(mode, -np.inf) < score:
                    scores[mode] = score
                    out["spill_" + mode] = (j, i)
    return out
