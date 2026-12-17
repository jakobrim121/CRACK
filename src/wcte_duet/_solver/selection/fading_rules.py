"""Attach only charge emitted before the visible-energy endpoint.
The remaining light, including the below-margin tail, stays unassigned.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def decisions(t, beam, F, b, Y, ids, q):
    if not t or not b:
        return {}, {}
    v = np.maximum(0.0, np.minimum(F[:, 0], Y[:, 0]))

    def support(z):
        return np.minimum(1.0, np.bincount(ids, weights=z)).sum()

    sites = support(v)
    st = len(np.unique(ids[v > 1.0e-10]))
    if st < minimum_pmts() or sites < minimum_pmts():
        return {}, {}
    odds = np.log(19.0)
    trial = np.log(2048.0 * 5.0)
    gain = t["gain"] > trial
    supported = t["score"] > trial + odds and t["difference"] > odds
    expected = t["predicted"] >= minimum_pmts()
    held = t["held"] > 0.0
    valid = supported and gain and held and expected
    costly = valid and t["difference"] > trial and t["held"] > odds
    occupied = support((v > 0.5).astype(float)) >= minimum_pmts()
    visible = valid and t["broad"] > 0.0 and t["area"] >= 4
    single = beam == t["species"]
    centered = abs(t["shift"]) <= 7.9883
    cutoff = bool(t["fading"])
    norm = 0.80 < t["amp"] < 1.20
    positive = t["change"] > odds
    untagged = t["source"] in ("endpoint", "independent")
    localized = single and centered and positive and untagged
    sp = single and beam == "pion"
    remainder = t["observed"] + t["observed_low"] > 0.5 * t["total"]
    tests = dict(
        supported=supported,
        base=valid,
        cost=costly,
        hard=valid and occupied,
        visible=visible,
        early=valid and untagged,
        strict=costly and visible,
        close=valid and centered,
        high=valid and t["held"] > odds,
        low=valid and cutoff,
        free=valid and not cutoff,
        direct=valid and single,
        local=valid and localized,
        strong=costly and localized,
        light=valid and remainder,
        clean=valid and localized and remainder,
        stop=valid and cutoff and remainder,
        stopped=valid and cutoff and localized,
        balanced=valid and norm,
        calibrated=visible and norm and centered,
        pion=valid and sp,
        pi_cut=costly and sp,
        pi_local=valid and sp and localized,
        pi_stop=valid and sp and cutoff,
        proton=valid and beam == "proton",
        narrow=costly and norm and visible,
        main=costly and remainder,
    )
    masks = {"fading_" + k: v for k, f in tests.items() if f}
    return dict(
        sites=sites, count=st, visible=visible, firm=valid, localized=localized, costly=costly
    ), masks
