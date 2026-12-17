"""Physical constraints on a short track fitted in unassigned light."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def tests(r):
    t = np.log(19.0)
    cost = 2.0 * np.log(max(2.0, r["observed"]))
    need = r["gain"] > cost + t and r["gain_held"] > cost
    exact = need and r["gain_pull"] > 1.645
    occupied = r["sites"] >= minimum_pmts() and r["sectors"] >= 4 and r["modules"] >= 4
    safe = occupied and r["held_sites"] >= 10.0
    visible = r["kept"] > 0.5
    supported = need and occupied and visible

    def above(name):
        return r[name] > t and r[name + "_held"] > 0.0

    had = above("straight") and above("tail")
    sharp = above("cloud")
    em = above("gamma")
    displaced = above("core")
    consistent = r["deviation"] < 0.5 and abs(r["time"]) < 1.0 and r["rms"] < 2.0
    close = r["complete"] < 0.55
    turned = r["pitch"] > 1.0
    calibrated = abs(r["amp"] - 1.0) < 0.20 and abs(r["light"] - r["charge"]) < 2.0 * np.sqrt(
        1.0 + r["light"] * 1.2
    )
    straight = supported and had and turned and em
    ridge = straight and sharp
    shape = ridge and safe and consistent
    first = r["groups"] == 1
    more = r["groups"] == 2
    # A compact displaced core can also approximate a pion at a fixed
    # transverse distance. Keep comparisons with a small negative margin.
    test = shape and r["core"] > -t
    precise = test and exact and calibrated
    chosen = shape and displaced
    primary = chosen and close and exact and calibrated
    compare = chosen and r["core_pull"] > 1.645 and r["gamma_pull"] > 1.645
    strict = primary and compare and r["held_sites"] >= minimum_pmts()
    limit = r["active"] and abs(r["shift"]) < 2.0 * 7.9883
    return dict(
        raw=supported,
        straight=straight,
        ridge=ridge,
        shape=shape,
        compact=test,
        precise=precise,
        charged=chosen,
        primary=primary,
        contrast=compare,
        strict=strict,
        consistent=chosen and limit,
        quiet=compare and limit,
        stable=chosen and exact and calibrated,
        bright=chosen and r["charge"] >= 60.0 and calibrated,
        sampling=chosen and r["sectors"] >= 6 and r["held_sites"] >= minimum_pmts(),
        test=test and close and calibrated,
        first=first and primary,
        additional=more and primary,
        both=chosen and (first or more),
        first_only=first and compare,
        angular=precise and limit,
        measured=shape and calibrated and close and limit,
        sharp=chosen and r["cloud_pull"] > 1.645,
        second=more and compare,
        short=chosen and r["length"] <= 2.0 * 7.9883,
    )


def attach(F, b, y, ids):
    if len(np.unique(ids[y > 1.0e-10])) < minimum_pmts():
        return
    G = np.column_stack((F, y))
    G[:, 0] = np.maximum(0.0, F[:, 0] - y)
    assert b and np.array_equal(F[:, 1:], G[:, 1:-1])
    assert G.min() >= -1.0e-8 and np.allclose(G.sum(1), 1.0, atol=1.0e-8, rtol=0.0)
    return G, b
