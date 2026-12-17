"""Use a measured delayed vertex as an auxiliary discriminator only."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def decisions(sp, s, track, chain):
    if sp == "muon" or not s or "fit" not in s:
        return {}
    a = s["fit"]
    h = s["late"]
    evidence = np.log(19.0)
    pitch = 7.9883
    real = a["sites"] >= minimum_pmts() and a["support"] >= minimum_pmts() and a["held"] > evidence
    inside = a["extent"] < 165.0 and abs(a["axial"]) < 165.0
    known = a["error"] < 3.0 * pitch and inside
    bright = h["held"] >= 15.0 and h["sites"] >= 30
    delayed = h["gap"] >= 100.0
    narrow = a["r68"] < 2.0
    high = real and known and bright and narrow
    if sp == "proton":
        return {
            key: 1
            for key, good in dict(
                flash=True,
                muon=high,
                early=real,
                late=real and delayed,
                local=real and known,
                clean=high and delayed,
                strong=real and bright,
                bright=bright and delayed,
            ).items()
            if good
        }
    if not chain or not real:
        return {}
    d = chain["decay"]
    sc = chain["scatter"]
    flat = chain["score"]
    cone = d["outside"] < 0.0 and d["coverage"] > 0.5
    win = d["evidence"] >= sc["evidence"]
    smooth = flat >= sc["evidence"]
    within = sc["evidence"] - max(flat, d["evidence"]) < evidence
    allowed = chain["cut"] < evidence
    near = lambda x: x["loss"] < evidence and x["chord"] < 4.0 * pitch
    tight = lambda x: x["loss"] < 0.5 * 2.0**2 and x["chord"] < 3.0 * pitch
    compatible = near(a["mu"]) and cone
    full = near(a["full"]) and allowed
    plausible = (compatible and win) or (full and smooth)
    likely = compatible or full
    close = tight(a["mu"]) or tight(a["full"])
    z = dict(
        endpoint=likely,
        shell=compatible,
        stopped=full,
        temporal=likely and within,
        clear=likely and high,
        constrained=plausible,
        contained=plausible and known,
        bright=plausible and high,
        joint=plausible and close,
        firm=likely and close and known,
        visible=compatible and full,
        prompt=allowed and likely and within,
        charged=compatible and win,
        sharp=close and cone and high and allowed,
        point=close,
        clock=late_time(h) and likely,
        strict=compatible and full and within,
        weak=likely and allowed,
    )
    # Positive side: a single slowing path and the decay-constrained
    # two-body model both end far from the measured flash.
    far = all(
        a[k]["loss"] > evidence and a[k]["held"] > 0.0 and a[k]["chord"] > 5.0 * pitch
        for k in ["mu", "full"]
    )
    out = {k: -1 for k, g in z.items() if g}
    if high and far:
        out["far"] = 1
        if not win:
            out["off"] = 1
    return out


def late_time(h):
    return h["gap"] > 100.0


def decay_basis(tests):
    """Allow a larger stopping-point uncertainty for a well-measured flash.

    The original route requires a close endpoint and a contained muon
    trajectory. A second route accepts the wider endpoint interval only
    when both the pion and the pion-to-muon trajectories agree with the
    flash and the delayed vertex passes the stronger light and timing tests.
    Neither route can remove an independent interaction tag here.
    """
    close = tests.get("pion_firm") == -1 and tests.get("pion_shell") == -1
    both = tests.get("pion_visible") == -1 and tests.get("pion_clear") == -1
    if close:
        return "close"
    if both:
        return "compatible_endpoints"
    return None
