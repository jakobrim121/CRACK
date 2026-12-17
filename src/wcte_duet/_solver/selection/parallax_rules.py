"""Re-evaluate measured secondary groups at a common beam apex.
The beam partition and the inclusive readout are always preserved.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def tests(r):
    odds = np.log(19.0)
    supported = r["sites"] >= minimum_pmts() and min(r["covered"], r["purity"]) > 0.5
    spread = r["spread_cm"] > 7.9883 / np.sqrt(12.0)
    core = r["near"] >= minimum_pmts()
    both = min(r["inside"], r["outside"]) > 0.0
    wide = r["projected"] >= 7.9883
    opposite = r["arc_pair"] >= 1.0

    def pass_test(k):
        return r[k] > odds and r[k + "_held"] > 0.0

    sharp = pass_test("sharp")
    full = pass_test("flight") and pass_test("cascade")
    shape = pass_test("shape") and pass_test("shower")
    valid = pass_test("need") and supported and sharp
    robust = valid and full and shape
    clear = robust and spread and core and both
    signal = valid and full and opposite and both and spread
    firm = valid and full and r["sharp_pull"] > 1.645 and r["flight_pull"] > 1.645
    charged = valid and both and min(r["flight"], r["cascade"]) > 0.0
    veto = (
        pass_test("need")
        and r["flight"] < -odds
        and r["shape"] < -odds
        and r["conversion_cm"] > 7.9883
    )
    clean = veto and spread and r["sharp_pull"] < 1.645
    return dict(
        simple=valid and full,
        robust=robust,
        clear=clear,
        wide=clear and wide,
        signal=signal,
        firm=firm,
        both=charged and opposite,
        shape=robust and opposite,
        strict=signal and shape,
        dominant=firm and signal,
        early=clear and opposite,
        visible=robust and core,
        core=valid and full and core and both,
        parallax=valid and full and spread,
        one=valid and full and spread and both,
        retain=valid and shape and both,
        veto=veto,
        clean=clean,
        delayed=clean and r["cascade"] < -odds,
        consistent=clean and r["flight_pull"] < -1.645,
    )


def candidates(F, b, W, note, beam, links):
    if not b:
        return {}
    restore = {}
    remove = {}
    identified = {}
    for j in range(1, W.shape[1]):
        for i in range(1, F.shape[1]):
            if i != b and np.array_equal(W[:, j], F[:, i]):
                identified[j] = i
    local = [
        identified[h["j"]] for h in links if h["j"] in identified and h["immediate"] and h["path"]
    ]
    for s in note["rows"]:
        j = s["j"]
        old = identified.get(j)
        if not old and (W[:, j] - F[:, 0]).max() > 1.0e-9:
            continue
        if old and s["linked"]:
            continue
        opts = tests(s)
        rank = min(s["flight"], s["cascade"])
        for name, tried in opts.items():
            if not tried:
                continue
            if name in ["veto", "clean", "delayed", "consistent"]:
                if old:
                    remove.setdefault(name, []).append((j, old))
                continue
            if old:
                continue
            restore.setdefault(name, []).append((rank, j))
            if name in ["simple", "clear", "signal", "firm", "core"]:
                if s["material"] == beam:
                    restore.setdefault(name + "_same", []).append((rank, j))
                if s["material"] == "pion":
                    restore.setdefault(name + "_pion", []).append((rank, j))
    # One competing first vertex cannot supply multiple separate first
    # groups in this reference. Rank simultaneous proposals by the weaker
    # likelihood contrast. Also test the case of an identified sibling.
    out = {}
    for name, lst in restore.items():
        _, j = max(lst)
        if name != "one" or F.shape[1] == 2:
            out[name] = ([(j, 0)], 0)
        if name in ["simple", "signal", "firm", "clear", "robust", "core", "strict"]:
            if len(local) == 1:
                out[name + "_joint"] = ([(j, 0)], local[0])
            elif not local:
                out[name + "_joint"] = ([(j, 0)], 0)
            if F.shape[1] == 2:
                out[name + "_first"] = ([(j, 0)], 0)
            if beam == "proton":
                out[name + "_on_proton"] = ([(j, 0)], 0)
            if beam == "pion":
                out[name + "_on_pion"] = ([(j, 0)], 0)
    for name, lst in remove.items():
        out[name] = (lst, 0)
    return {"parallax_" + key: v for key, v in out.items()}


def apply(F, b, W, cols, target):
    from .channel_rules import apply as revise

    if not target:
        return revise(F, b, W, cols)
    assert len(cols) == 1 and cols[0][1] == 0 and target != b
    G = F.copy()
    u = W[:, cols[0][0]]
    G[:, 0] = np.maximum(0.0, G[:, 0] - u)
    G[:, target] += u
    assert np.array_equal(G[:, b], F[:, b]) and np.allclose(G.sum(1), 1.0, rtol=0.0, atol=1.0e-9)
    return G, b
