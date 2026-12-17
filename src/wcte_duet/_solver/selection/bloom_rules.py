"""Permit exchanges only between measured beam and as-yet unassigned charge.
All original groups, all established incoming splits and the tag are protected.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .shared_rules import balanced


def variants(note, Y, F, b, U, j, ids, q):
    if not b or not j:
        return {}, {}
    B = F[:, b]
    old = U[:, j]
    w = np.minimum(q, 2.0)
    same = 2.0 * (w @ np.minimum(B, old)) / max(0.001, w @ (B + old))
    if same < 0.95:
        return {}, {}
    law, mean, conservative, claimed, lower, upper, assigned = Y.T
    room = np.maximum(0.0, np.minimum(F[:, 0], U[:, 0]))
    length = note["length"]
    origin = note["origin"]
    independent = min(note["held"], note["ring"]) > 0.0 and note["sectors"] >= 4
    visible = note["coverage"] >= minimum_pmts() and note["gain"] > np.log(19.0)
    stable = independent and visible and note["consistency"] > 0.95
    better = min(note["delta"], note["prior"]) > np.log(19.0) and note["retained"] > 0.0
    # The short-track test spans at most three median PMT pitches of flight.
    early = length <= 3.0 * 7.9883
    difference = length + 7.9883 < origin
    excess = note["old"] - note["charge"]
    pull = excess / np.sqrt(1.0 + 1.2 * note["charge"] + (0.15 * note["charge"]) ** 2)
    common = np.minimum(lower, np.minimum(claimed, conservative))
    possible = np.maximum(upper, np.maximum(claimed, assigned))
    # Round only where a one-photoelectron pulse dominates. Test a
    # resolution envelope in addition to continuous estimates.
    total = np.maximum(1.0, np.round(q / 1.0527089682))

    def snap(x):
        return np.clip(np.floor(x * total + 0.5) / total, 0.0, 1.0)

    l0 = np.where(q < 1.5, snap(common), common)
    u0 = np.where(q < 1.5, snap(possible), possible)
    soft_min = np.minimum(common, l0)
    soft_max = np.maximum(possible, u0)
    info = dict(
        active=True,
        old_dice=same,
        independent=independent,
        stable=stable,
        better=better,
        early=early,
        shorter=difference,
        pull=pull,
        prior_count=F.shape[1] - 1,
    )
    proposals = {}

    def store(name, new, fixed=False):
        v = np.clip(new, 0.0, B + room)
        if fixed:
            v = balanced(B, v, q)
        if np.max(abs(v - B)) < 1.0e-9:
            return
        if len(np.unique(ids[v > 1.0e-10])) < minimum_pmts():
            return
        assert v.min() > -1.0e-10 and np.max(v - B - room) < 1.0e-9
        if fixed:
            assert abs(q @ (v - B)) < 1.0e-8
        proposals["port_" + name] = v

    def restrict(a, t):
        return np.minimum(t, np.maximum(B, a))

    envelope = restrict(common, possible)
    broad = restrict(soft_min, soft_max)
    strongly = restrict(np.maximum(0.0, 2.0 * common - 1.0), np.minimum(1.0, 2.0 * possible))
    local = restrict(np.maximum(0.0, 2.0 * lower - 1.0), np.minimum(1.0, 2.0 * upper))
    if visible:
        store("all", mean)
        store("certain", strongly)
        store("balanced", envelope, True)
        store("shape", strongly, True)
        store("steady", local, True)
        store("compact", restrict(l0, u0), True)
        store("area", broad, True)
        store("direction", restrict(common, np.maximum(upper, claimed)), True)
        store("incoming", restrict(common, np.maximum(common, snap(possible))), True)
        if early:
            store("early", mean)
    if stable:
        store("confident", strongly)
        store("same", strongly, True)
        store("close", local, True)
        store("segment", restrict(common, np.maximum(upper, claimed)), True)
        if better:
            store("challenger", mean)
            if early:
                store("brief", mean)
                store("brief_clip", envelope)
            if difference:
                store("less", mean)
                store("less_clip", envelope)
            if early and difference:
                store("edge", mean)
                store("edge_clip", envelope)
                store("edge_core", restrict(lower, upper))
                if pull > 2.0:
                    store("restricted", mean)
                    store("restricted_clip", envelope)
        if early and pull > 2.0:
            store("early_high", mean)
            store("early_high_clip", envelope)
        if early and note["agreement"] < 0.5 and pull > 2.0:
            store("challenge", mean)
            store("challenge_core", restrict(lower, upper))
    return info, proposals
