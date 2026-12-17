"""Temporal evidence before the fitted pion stop. Does not revise any ring."""

from wcte_duet.settings import minimum_pmts
from math import log


def tests(v):
    modes = {}
    odds = log(19.0)
    if not v:
        return {}
    for key, a in v["views"].items():
        if a["area"] < minimum_pmts() or a["nmod"] < 4:
            continue
        p, e = a["point"], a["flight"]

        def hit(o):
            return o["score"] > odds and o["held"] > odds and o["strength"] > odds

        point = hit(p)
        flight = hit(e)
        both = point and flight
        early = a["late"] < -0.55
        before = a["causal"] < 0.0
        joint = both and min(p["cv"], e["cv"]) > odds and min(p["block"], e["block"]) > 0.0
        stable = joint and max(p["difference"], e["difference"]) < 15.9766
        near = abs(v["range_alt"] - v["range_full"]) < 15.9766
        clear = min(p["advance"], e["advance"]) > 1.0
        majority = a["share"] > 1.0 / 3.0
        bright = a["share"] > 0.25
        short = a["cm"] < v["range_full"] + 2.0 * 7.9883
        active = both and early
        rules = dict(
            point=point,
            flight=flight,
            both=both,
            early=active,
            prompt=both and before,
            timing=joint,
            held=joint and early,
            aligned=stable,
            sharp=stable and early and near,
            clean=joint and early and near,
            first=active and clear,
            agreement=active and near,
            major=majority and both,
            bright=bright and both,
            initial=bright and active,
            accepted=joint and bright,
            large=joint and majority,
            wide=joint and bright and early,
            causal=joint and before,
            strong=active and majority,
            slow=early and majority and point,
            signal=early and bright and point,
            main=active and not v["through"] and short,
            high=joint and active and clear and near,
            quarter=point and bright,
            third=point and majority,
            tight=stable and before,
            only=point and early and clear,
        )
        for name, take in rules.items():
            modes[key + "_" + name] = bool(take)
    return modes
