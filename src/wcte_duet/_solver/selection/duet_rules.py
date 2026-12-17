"""Alternative supported chains with an electromagnetic-pair check."""

from . import sprout_rules
from . import coincident_rules
from . import pairlight_rules
from . import fork_rules


def collect(F, b, ids, sp, active, data):
    P = sprout_rules.collect(F, b, ids, sp, active, data)
    if "depth" in data:
        z, Y = data["depth"]
        for key, j in coincident_rules.choose(z["rows"]).items():
            P[key] = coincident_rules.remove(F, b, j)
    if "pairlight" in data:
        z, Y = data["pairlight"]
        P.update(pairlight_rules.options(z, F, b, Y, ids, active))
    if "sight" in data and active:
        z, Y = data["sight"]
        alt = fork_rules.evidence(z, F, b, Y, ids, sp)
        if sp == "pion":
            alt.update(sprout_rules.pion(z, F, b, Y, ids))
        P.update({"sight_" + name: v for name, v in alt.items()})
    return P


def decide(
    P,
    F,
    b,
    merge="single",
    spectrum="base",
    extra="budget",
    pair="none",
    neutral="none",
    screen="none",
    allow=True,
    guard="strong",
    first="held",
    second="direct",
    pi="either",
    early="both",
    late="clear",
    multipi=False,
    **kwargs,
):
    m = F.shape[1] - 1
    if m < 2:
        return
    if "coincide_finer" in P and (merge == "all" or (merge == "single" and m == 2)):
        return P["coincide_finer"], "beam"
    Q = dict(P)
    for tag in (first, second, "pion_" + pi):
        candidate = "sight_" + tag
        if (
            spectrum == "sight"
            or (spectrum == "early" and m == 2)
            or (spectrum == "late" and m >= 3)
        ):
            if candidate in P:
                Q[tag] = P[candidate]
            else:
                Q.pop(tag, None)
        elif spectrum == "agree" and candidate not in P:
            Q.pop(tag, None)
        elif spectrum == "union" and candidate in P:
            Q.setdefault(tag, P[candidate])
        elif spectrum == "confirm" and candidate in P:
            Q[tag] = P[candidate]
        elif spectrum == "dual" and candidate in P and tag not in P:
            if "sight_nominal" in P or "sight_pion_secure" in P:
                Q[tag] = P[candidate]
        elif spectrum == "firm" and tag in P and candidate not in P:
            if not ("nominal" in P or "pion_secure" in P):
                Q.pop(tag, None)
    if m >= 3:
        for k in ("pairlight_" + pair, "pairlight_" + neutral):
            if k in P:
                return P[k], k
        if "pairlight_" + screen in P:
            for k in ("radial_sparse", "ripple_sparse", "relay_" + late, second, "pion_" + pi):
                Q.pop(k, None)
    if m == 2 and ("relay_" + early not in Q) and first not in Q:
        for name in extra.split("+"):
            label = "radial_strong" if name == "grid" else "relay_" + name
            if label in Q:
                early = name
                Q["relay_" + name] = Q[label]
                break
    return sprout_rules.decide(
        Q,
        F,
        b,
        first=first,
        second=second,
        pi=pi,
        usepi=multipi,
        late=late,
        early=early,
        guard=guard,
        veto=True,
        prefer=allow,
        **kwargs,
    )
