"""Compare a finite slowing hadron and displaced shower at the reconstructed origin.
Protect the incoming light and every observed connection. The inclusive view is unchanged.
"""

import numpy as np
from ..views.network_view import neighbors, water
from ..beam.beam_profile import profile
from ..views.radiance_view import candidates, PORT, GAIN
from ..views.wavefront_view import clocks
from ..views.isolated_view import rules


def measure(result, beam, times_ns):
    W = result["baseline"]
    z = result["secondary_evidence"]
    if beam == "muon" or not z:
        return []
    g = W["groups"]
    b = W["beam_column"]
    q = g["charges"]
    ids = g["pmt_ids"]
    Wf = g["fractions"]
    pos, norm, rev, *_ = water(beam)
    i = rev[ids]
    # Use the same origin for charge and time. Fallbacks are geometric estimates
    # only, with no assumption that the incoming particle actually interacted.
    event = result.get("candidate") or result.get("first_vertex")
    if event:
        vertex = np.asarray(event["vertex_cm"]) - PORT
    else:
        vertex = np.array([0.0, 0.0, profile(ids, q, Wf[:, [0, b]], beam)[1][0]])
        d = W["geometry_q"]["mixed"]["original_record"]
        entry = d.get("entry")
        if entry and d.get("physical") == d.get("beam_before") and entry.get("end_cm") is not None:
            vertex = np.array(entry["end_cm"]) + [0.0, 0.0, 134.8763]
    wave = clocks(W, beam, np.asarray(times_ns), {"best": {"xyz": vertex + PORT}})
    # A split is already accepted in R. Include the post-scatter light among
    # competing sources without changing its ownership or the primary tag.
    whole = result["groups"]["fractions"]
    F = np.zeros((len(pos), whole.shape[1]))
    np.add.at(F, i, (q / GAIN)[:, None] * whole)
    K = neighbors(beam)
    y = np.maximum(0.0, F.sum(1) - F[:, b])
    rows = []
    for s, t in zip(z, wave, strict=True):
        j = s["j"]
        assert j == t["j"]
        if s["path"]:
            rows.append(dict(j=j, linked=True))
            continue
        u = F[:, j]
        x = np.maximum(0.0, y - u)
        background = 0.9 * (K @ x) + (0.1 * x.sum() + 1.0) / len(x)
        info, *_ = candidates(vertex, pos, norm, u, y, background)
        r = dict(
            j=j,
            linked=False,
            fixed=info["fixed"] - info["shower"],
            free=info["unbounded"] - info["shower"],
            global_ll=t["global_ll"],
            local=t["local"],
            narrow=t["narrow"],
            origin=event["source"] if event else "profile",
        )
        assert np.all(
            np.isfinite([r[key] for key in ("fixed", "free", "global_ll", "local", "narrow")])
        )
        rows.append(r)
    return rows


modes = (
    "absoluteS",
    "budgetS",
    "supportedS",
    "jointS",
    "eitherS",
    "unboundS",
    "quietS",
    "guardS",
    "looseS",
    "voteS",
    "concurS",
)


def policies(s, r):
    assert r["j"] == s["j"] and r["linked"] == s["path"]
    if r["linked"]:
        return dict.fromkeys(modes, True)
    local = s["coherence"] > s["around"]
    shape = s["h"] > s["e"]
    keep = rules(s)["restoreC"]
    light = r["fixed"] > 0.0
    free = r["free"] > 0.0
    timing = r["global_ll"] > 0.0
    narrow = r["local"] > 0.0
    joined = r["fixed"] + r["global_ll"] > 0.0
    # Timing and yield are correlated. Signs below are diagnostic tests,
    # not multiplied posterior probabilities. A trajectory always takes priority.
    return dict(
        absoluteS=keep and light,
        budgetS=(local or shape) and light,
        supportedS=keep and (light or (timing and narrow)),
        jointS=keep and joined,
        eitherS=keep and (light or timing),
        unboundS=keep and free,
        quietS=keep and (light or (timing and narrow and s["from_X"])),
        guardS=keep and (s["from_X"] or (timing and narrow and light)),
        looseS=keep and (s["from_X"] or light or (timing and narrow)),
        voteS=(local or shape) and (int(light) + int(timing) + int(narrow) >= 2),
        concurS=keep and (s["from_X"] or (timing and narrow)) and (light or timing),
    )
