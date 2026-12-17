"""Compare through-going charged continuations using only measured histories."""

from wcte_duet.settings import minimum_pmts
from ..tracks.continuation_test import join
import numpy as np


def classify(v, beam):
    m = v["models"]
    odds = np.log(19.0)

    def score(name):
        return m.get(name, {}).get("score", -1.0e9)

    winner = max(m, key=score)
    track = max(score("loss"), score("elastic"))
    prior = max(score("smooth"), score("decay"))
    h = m[winner]
    has = h["score"] > v["ambient"] + odds
    supported = has and h["effective"] >= minimum_pmts()
    strong = abs(track - prior) > odds
    present = winner in ("loss", "elastic")
    valid = supported and min(h["primary"], h["outgoing"]) > minimum_pmts()
    simple = winner == "smooth"
    lepton = winner == "decay"
    # A muon must range out or exit. To challenge an in-flight tag from
    # a smooth path, require it to have reached one of the same endpoints.
    final = h["complete"]
    smooth0 = m.get("smooth", {}).get("best_complete")
    finish = smooth0 if smooth0 is not None else -1.0e9
    ref = max(finish, score("decay"))
    both = valid and strong
    plans = dict(
        available=has,
        active=valid,
        clear=both,
        motion=both and present,
        full=both and final,
        near=valid and final and not present,
        merge=has and simple,
        decay=has and lepton,
        before=both and present and not final,
        lepton=both and lepton,
        passive=both and not present,
        unbroken=both and simple,
        terminal=both and not present and final,
        exits=valid and ref > track + odds,
        neutral=valid and score("decay") > track + odds,
        stronger=both and track > prior + 2 * odds,
        prior=both and prior > track + 2 * odds,
        constrained=valid
        and track > prior + odds
        and track > v["base"] + odds
        and track > v["cut"] + odds,
        good=valid and present and track > prior + odds,
        credible=valid and present and track > prior + odds and h["amp"] > 0.8 and h["amp"] < 1.2,
    )
    return winner, track - prior, plans


def partitions(v, beam, F, b, W, links):
    if not b:
        return {}
    j = v["right"]
    if j >= W.shape[1] or not any(a["j"] == j and a["immediate"] and a["path"] for a in links):
        return {}
    z = next((i for i in range(1, F.shape[1]) if i != b and np.array_equal(F[:, i], W[:, j])), None)
    if not z:
        return {}
    win, delta, p = classify(v, beam)
    if not p["available"] or win not in ("smooth", "decay"):
        return {}
    grey = win == "decay"
    joined = join(F, b, z, grey=grey)
    use = {
        "continuation": True,
        "merge": not grey,
        "muon": grey,
        "strong": p["passive"],
        "completed": p["terminal"],
        "lepton": p["lepton"],
        "full_smooth": p["terminal"] and not grey,
        "stop": p["near"],
        "margin": p["prior"],
    }
    return {k: joined for k, val in use.items() if val}
