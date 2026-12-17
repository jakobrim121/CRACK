"""Competing ordered scatter hypotheses. No explicit trigger or label input."""

from wcte_duet.settings import minimum_pmts
import numpy as np

MODES = (
    "open",
    "direct",
    "resolved",
    "previous",
    "first",
    "twice",
    "proton",
    "safe",
    "early",
    "spaced",
    "clear",
    "coupled",
)


def candidates(note, beam):
    if not note or not note.get("fits"):
        return {}
    fits = [e for e in note["fits"] if min(e["sites"]) >= minimum_pmts() and e["minpull"] >= -2.0]
    if not fits:
        return {}
    odds = np.log(19.0)
    one = next((v for v in fits if v["order"] == 1), None)

    def both(allow=True, step=0.0):
        z = max(fits, key=lambda v: v["bf"] - step * (v["order"] - 1))
        if z["bf"] <= 0:
            return None
        if z["order"] == 2 and (not allow or z["bf"] <= step):
            return one
        return z

    out = {}
    for name in MODES:
        a = both(step=odds if name in ("safe", "twice", "coupled", "clear") else 0.0)
        if not a:
            continue
        if name == "twice" and a["order"] != 2:
            continue
        if name == "early" and a["order"] == 2 and one and a["early"] >= one["early"]:
            continue
        if name == "previous" and not note["previous"]:
            continue
        if name == "first" and note["previous"]:
            continue
        if name in ("proton", "safe") and beam != "proton":
            continue
        if a["bf"] <= (0.0 if name == "open" else odds):
            continue
        if name != "open" and min(a["whole"], a["capped"], a["independent"]) <= 0.0:
            continue
        if name in ("resolved", "spaced", "safe", "coupled", "clear") and min(
            q["pitch"] for q in a["jumps"]
        ) < (1.0 if name == "spaced" else 0.5):
            continue
        if name == "safe" and note["previous"]:
            continue
        if name == "clear" and a["bf"] <= 2.0 * odds:
            continue
        if name == "coupled" and one and a["order"] == 2 and abs(a["early"] - one["early"]) < 5.0:
            continue
        if name == "early" and a["early"] > 0.5 * note["length"]:
            continue
        if name not in ("open", "direct") and beam == "pion":
            # Protect decays by comparing the first turn to the maximum
            # two-body deflection at the inferred Cherenkov velocity.
            z = a["jumps"][0]
            pstar = (139.57039**2 - 105.6583755**2) / (2 * 139.57039)
            beta = 1.0 / (1.344 * np.cos(np.radians(z["opening"])))
            if z["turn"] < np.degrees(
                np.arcsin(
                    min(1.0, pstar * np.sqrt(max(0.0, 1 - beta * beta)) / (105.6583755 * beta))
                )
            ):
                continue
        out[name] = a
    return out


def apply(F, b, Y, orig, proposal, ids):
    j = proposal["start"]
    n = proposal["order"]
    active = Y[:, j : j + n]
    # Arrival-time transfer can move a little charge between the beam and
    # unassigned. Preserve its total and the old allocation on unsupported PMTs.
    first = F[:, b].copy()
    share = np.divide(
        active, orig[:, None], out=np.zeros_like(active), where=orig[:, None] > 1.0e-10
    )
    share[orig <= 1.0e-10, 0] = 1.0
    left = first[:, None] * share
    rest = first - left.sum(1)
    assert rest.min(initial=0.0) >= -1.0e-9
    allparts = np.column_stack((left, np.maximum(0.0, rest)))
    if min(len(np.unique(ids[x > 1.0e-10])) for x in allparts.T) < minimum_pmts():
        return F
    v = np.column_stack((F, allparts[:, 1:]))
    v[:, b] = allparts[:, 0]
    assert np.allclose(v.sum(1), F.sum(1), atol=1.0e-9, rtol=0.0)
    return v
