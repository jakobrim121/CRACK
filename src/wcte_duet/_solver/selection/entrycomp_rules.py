"""Measured start likelihood after proposing a short entrance trajectory."""

from wcte_duet.settings import minimum_pmts
from .sliver_rules import tests
import numpy as np


def options(spec, F, b, Y, ids, active):
    r = spec["initial"]
    J = spec["columns"]
    other = spec["old"]
    t = np.log(19.0)
    options = tests(r, active)
    beam = J[0]
    present = r["tag"] > 0
    assert (b or 0) == r["tag"] and len(J) == (3 if b else 1)
    if b:
        prior, both = J[1:]
    else:
        prior = {k: 0.0 for k in beam}
        both = beam

    def secure(z):
        return (
            z["near"] > 0.5
            and min(z["entry"], z["longer"]) > 0.0
            and z["robust"] > t
            and z["angle"] < 6.0
            and z["pull"] < 2.0
            and z["timing"] < 4.0
        )

    def win(z, before, *fields):
        return all(z[a] > max(0.0, before[a]) + t for a in fields)

    shot = secure(beam)
    already = secure(prior)
    same = secure(both)
    vague = (not already) and (prior["near"] < 0.5 or prior["entry"] < 0.0 or prior["score"] < 0.0)
    full = win(beam, prior, "full", "covered")
    entry = win(beam, prior, "entry", "longer")
    lead = win(beam, prior, "score", "robust")
    early = win(beam, prior, "arc", "broad")
    unified = win(both, prior, "full", "covered")
    launch = win(both, prior, "entry", "longer")
    superior = win(both, beam, "score", "robust")
    independent = shot and entry and lead
    reliable = (
        min(beam["earlyFrac"], beam["lateFrac"]) > 0.5
        and r["visible"] - 1.645 * r["spread"] >= minimum_pmts()
    )
    direct = bool(
        other
        and other["direct"] > t
        and other["direct_held"] > 0.0
        and other["hs"] >= minimum_pmts()
        and other["hc"] > 0.5
        and other["hp"] > 0.5
        and other["raw"] < -t
        and other["full"] < 0.0
    )
    gamma = bool(
        other
        and other["raw"] > t
        and other["full"] > t
        and other["raw_held"] > 0.0
        and other["full_held"] > 0.0
    )
    strong = "strict" in options
    good = "lead" in options
    certain = "clear" in options
    viable = "raw" in options
    prior_valid = already and prior["covered"] > 0.0
    obvious = shot and reliable and lead and (entry or early) and full
    component = obvious and vague
    single = shot and reliable and same and superior and launch
    flags = dict(
        swapped=strong and component,
        clean=strong and obvious,
        shape=viable and obvious,
        striking=strong and shot and entry and full and vague,
        accurate=good and component,
        held=good and independent and vague,
        new=strong and independent and vague,
        early=strong and shot and reliable and early and vague,
        extended=strong and single,
        shared=strong and same and launch and unified,
        local=strong and independent,
        poor=certain and shot and reliable and not already,
        compatible=certain and shot and reliable and not prior_valid,
        credible=strong and shot and reliable and vague and (entry or full),
        off="off" in options and shot and not prior_valid,
        alone=certain and shot and vague,
        first=viable and component,
        primary=viable and shot and full and entry and vague,
        supplied=viable and (not present or component) and reliable,
        empty=not present and good,
        all=strong and shot and entry and reliable and not prior_valid,
    )
    if not any(flags.values()):
        return {}
    x = Y[:, 0]
    new = {}
    if len(np.unique(ids[x > 1.0e-10])) < minimum_pmts():
        return new
    G = np.column_stack((F, x))
    G[:, 0] -= x
    splits = (G, F.shape[1])
    if b:
        A = G[:, :-1].copy()
        A[:, b] += x
        C = G[:, :-1].copy()
        C[:, 0] += C[:, b]
        C[:, b] = x
        join = (A, b)
        swap = (C, b)
    else:
        join = swap = splits
    for H, tb in (splits, join, swap):
        assert tbound(H, tb)

    def plan():
        if direct and not same:
            return splits
        if same and superior and not gamma:
            return join
        return swap

    for k, v in flags.items():
        if not v:
            continue
        new["entrance_" + k] = plan()
        if k in (
            "swapped",
            "primary",
            "all",
            "new",
            "clean",
            "credible",
            "poor",
            "supplied",
            "first",
            "extended",
            "shared",
            "held",
        ):
            new["union_" + k] = join
            new["only_" + k] = swap
            new["free_" + k] = splits
    return new


def tbound(H, tb):
    return (
        0 < tb < H.shape[1]
        and H.min() > -1.0e-8
        and np.allclose(H.sum(1), 1.0, rtol=0.0, atol=1.0e-8)
    )
