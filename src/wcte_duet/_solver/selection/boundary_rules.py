"""Protect initial beam grouping using a local and a full-path comparison.
The two actions are mutually exclusive. No operation changes the inclusive view.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .unify_rules import decisions as smooth
from .continuous_rules import merge as merge
from .truncation_rules import choose, release as release

PITCH = 7.9883


def delayed(late):
    return (
        late.get("sites", 0) >= minimum_pmts()
        and late.get("modules", 0) >= 3
        and late.get("held", 0.0) >= 5.0
    )


def continuous(r):
    # The fitted turn has to compete with the ordinary trajectory including
    # its measured yield. If the two pieces look separate near their common
    # boundary even after withholding the leading module, protect both.
    if "unify_raw" not in smooth(r) or r["check_winner_score"] >= 0.0:
        return {}
    danger = (
        r["check_jump_held"] > 0.0
        and r["check_jump_agreement"] <= PITCH
        and r["check_jump_pitch"] >= 0.5
    )
    good = (
        r["check_null_pre"] > 0.5 and r["check_null_post"] > 0.5 and r["check_null_overlap"] > 0.75
    )
    same = r["check_jump_pitch"] < 0.5 or r["check_jump_held"] <= 0.0
    near = not danger
    # Demand support in both parts for the prior continuous trajectory.
    return dict(
        plain=True,
        local=near,
        agreed=near and good,
        strong=good and same,
        cover=good and min(r["check_null_pre"], r["check_null_post"]) > 0.75,
        dark=near and r["check_jump_held"] <= 0.0,
        light=near and r["check_jump_pitch"] < 1.0,
    )


def join(rows, late):
    if delayed(late):
        return {}
    ranks = {}
    for r in rows:
        for mode, act in continuous(r).items():
            score = (r["check_winner_score"], r["j"])
            if act:
                ranks[mode] = min(ranks.get(mode, (np.inf, 0)), score)
    return {k: j for k, (_, j) in ranks.items()}


def trim(r, tag, cut, full):
    if not tag["supported"] or not choose(r).get("excess"):
        return {}
    d = r["depth"]
    D = abs(cut - d)
    E = abs(full - d)
    smooth = 1.0 / (1.0 + (min(D, E) / (2.0 * PITCH)) ** 2)
    agree = max(D, E) <= 2.0 * PITCH
    sep = abs(r["length"] - d)
    near = D <= 2.0 * PITCH
    nearer = D < abs(cut - r["length"])
    same = min(D, E) <= 2.0 * PITCH
    support = tag["strict"] and same
    return dict(
        all=1.0,
        strict=float(tag["strict"]),
        cut=float(near),
        either=float(same),
        both=float(agree),
        support=float(support),
        full=float(E <= 2.0 * PITCH),
        nearer=float(nearer),
        smooth=smooth,
        weighted=0.5 + 0.5 * smooth,
        half=0.5,
        partial=1.0 if same else 0.5,
        bracket=float(near or (D < 0.5 * sep and E < 0.5 * sep)),
        none=0.0,
    )
