"""Cross-check the optical kink and possible lepton continuation.
Retain prior readouts. A late stopping signal alone cannot create a split.
"""

from ..selection.natural_rule import flags, variants
from ..selection.through_rule import classify, partitions
import numpy as np


def full_range_elastic(diagnostics):
    """Return the first turn if a continuing pion has strong elastic support.

    An elastic collision can leave the outgoing pion enough energy to reach
    its normal light endpoint. Compare that hypothesis with decay and with
    both an uninterrupted and a shortened beam. Require an independently
    fitted bend that survives checks on bright and quiet detector modules.
    """
    continuation = diagnostics.get("continuation_trial")
    bend = diagnostics.get("natural_trial")
    if not continuation or not bend:
        return None
    trial = continuation[0]
    models = trial["models"]
    if not {"elastic", "smooth", "decay"}.issubset(models):
        return None
    winner, _, checks = classify(trial, "pion")
    if winner != "elastic" or not checks["full"]:
        return None
    # There is no early loss of light to corroborate this interpretation.
    # Require the stronger contrast against smooth motion and pion decay.
    if not (checks["stronger"] and checks["constrained"] and checks["credible"]):
        return None
    if not flags(bend[0], "pion").get("strict"):
        return None

    # The continuation search also tries a different break point. Only
    # credit the measured first junction if that is where the fit turned.
    geometry = diagnostics["base"]["baseline"]["geometry_q"]
    if not geometry["first_turn_retained"] or not geometry["turns"]:
        return None
    if not np.isclose(models["elastic"]["L"], trial["distance"], rtol=0, atol=1e-6):
        return None
    return geometry["turns"][0]


def binary(beam, prev, a=None, t=None):
    if beam == "muon":
        return
    z = flags(a, beam) if a else {}
    v = classify(t, beam)[2] if t and beam == "pion" else {}
    kink = bool(z.get("decay"))
    early = bool(v.get("before"))
    return dict(
        supported=bool(prev["supported"] or early or kink),
        strict=bool(prev["strict"] or early or kink),
        kink=bool(prev["supported"] or kink),
        kink_strict=bool(prev["strict"] or kink),
    )


def hypotheses(beam, F, b, W, links, q, ids, tag, prior, natural=None, paths=None):
    if not b or beam == "muon":
        return {}
    a, Y = natural if natural else (None, None)
    t, _ = paths if paths else (None, None)
    z = flags(a, beam) if a else {}
    v = classify(t, beam)[2] if t and beam == "pion" else {}
    out = {}
    if F.shape[1] == 2 and a and z.get("visible"):
        tests = variants(a, beam, F, b, Y, ids, q)
        for label in ["conditional", "preserved", "direct"]:
            h = tests.get(label + "_kinematic")
            d = tests.get(label + "_distinct")
            if h is not None:
                out[label] = (h, b)
                if tag["supported"]:
                    out[label + "_flight"] = (h, b)
                if z["decay"]:
                    out[label + "_strong"] = (h, b)
            if d is not None and tag["supported"]:
                out[label + "_angle"] = (d, b)
    if t and v.get("decay") and not tag["supported"]:
        old = partitions(t, beam, F, b, W, links)
        if "muon" in old:
            move = old["muon"]
            out["lepton_only"] = move
            if F.shape[1] == 3:
                out["simple_only"] = move
            if v.get("lepton"):
                out["strong_only"] = move
            if prior["natural"] or prior["decay_compatible"]:
                out["natural_only"] = move
            # Compare the full measured trajectory with the complete two-body
            # source, independently of the old optical grouping.
            if t["models"]["decay"]["score"] > t["base"] + np.log(19.0):
                out["better_only"] = move
    return out


def combine(out):
    joint = {}
    for label in [
        "conditional",
        "conditional_angle",
        "preserved",
        "direct",
        "conditional_strong",
        "conditional_flight",
    ]:
        for tag in ["simple", "natural", "strong", "lepton", "better"]:
            if label in out or tag + "_only" in out:
                key = label + "_with_" + tag
                assert key not in out and key not in joint
                joint[key] = out.get(label, out.get(tag + "_only"))
    return {**out, **joint}
