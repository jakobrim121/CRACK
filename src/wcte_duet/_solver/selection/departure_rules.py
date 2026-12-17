"""Keep or reclassify the released light, with all other columns protected."""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..light.exchange_light import apply


def checks(note):
    a = note.get("arm")
    c = note.get("branch")
    d = note.get("direct")
    odds = np.log(19.0)
    yes = note["sites"] >= minimum_pmts() and note["prompt"] >= 15.0
    primary = note["mode"] == "port_challenge"
    full = note["prompt"] >= 30.0 and note["height"] >= 30.0
    one = bool(a and a["sites"] >= minimum_pmts() and a["need_held"] > 0.0 and a["cascade"] > 0.0)
    two = bool(c and c["sites"] >= minimum_pmts() and c["need_held"] > 0.0 and c["template"] > 0.0)
    direct = bool(d and d["shared"] >= minimum_pmts() and d["held"] > 0.0 and d["evidence"] > odds)
    path = bool(two and c["difference"] > odds)
    core = bool(one and a["flight"] > odds)
    track = bool((path or core) and direct)
    against = bool(
        (a and a["flight"] < -odds and a["cascade"] < -odds)
        or (c and c["difference"] < -odds and c["template"] < -odds)
    )
    preferred = bool(core or path)
    supported = bool(
        (core and path)
        or (path and direct and c["shape_held"] > 0.0)
        or (core and direct and a["shape_held"] > 0.0)
    )
    clear = bool(
        (
            a
            and min(a["flight"], a["cascade"]) > odds
            and min(a["flight_held"], a["cascade_held"]) > 0.0
        )
        or (c and min(c["difference"], c["template"]) > odds and c["track_held"] > 0.0)
    )
    return dict(
        yes=yes,
        primary=primary,
        full=full,
        one=one,
        two=two,
        direct=direct,
        path=path,
        core=core,
        track=track,
        against=against,
        preferred=preferred,
        supported=supported,
        clear=clear,
    )


def decisions(note, Y, F, b, ids, q):
    out = {}
    flags = checks(note)
    s = Y[:, 0]
    B = F[:, b]
    assert b == note["tag"] and max(s - B - F[:, 0]) < 1.0e-8 and s.min() >= -1.0e-10
    G, _ = apply(F, b, s)
    rest = np.maximum(0.0, B - s)
    ready = flags["yes"] and len(np.unique(ids[rest > 1.0e-10])) >= minimum_pmts()
    if ready:
        V = np.column_stack((G, rest))
        V[:, 0] -= rest
        assert V.min() > -1.0e-8 and np.allclose(V.sum(1), 1.0, atol=1.0e-8, rtol=0.0)

    def try_one(name, take, allow=True, need=False):
        if not allow:
            return
        split = take and ready
        if need and not split:
            return
        out["depart_" + name] = (V if split else G, b, "add" if split else "release")

    full = flags["full"]
    strong = flags["primary"]
    if strong:
        try_one("discard", False)
        for name in [
            "one",
            "two",
            "core",
            "path",
            "preferred",
            "supported",
            "clear",
            "direct",
            "track",
        ]:
            try_one(name, flags[name])
        try_one("all", True)
        try_one("all_full", True, full)
        try_one("any", flags["one"] or flags["two"] or flags["direct"])
        try_one("open", not flags["against"])
        try_one("full", flags["preferred"], full)
        try_one("safe", flags["supported"], full)
        try_one("signal", flags["preferred"], need=True)
        try_one("pair", flags["clear"], need=True)
        try_one("light", True, need=True)
        try_one("wide", flags["preferred"] or flags["direct"], full)
        try_one("count", not flags["against"], full)
        try_one("body", flags["preferred"], full and (flags["preferred"] or flags["against"]))
        if Y.shape[1] > 1 and ready:
            original = V
            V = V.copy()
            V[:, 0] += V[:, -1]
            V[:, -1] = V[:, 0] * Y[:, 1]
            V[:, 0] -= V[:, -1]
            if len(np.unique(ids[V[:, -1] > 1.0e-10])) >= minimum_pmts():
                try_one("attributed", flags["preferred"])
                try_one("direct_only", flags["direct"])
            V = original
    try_one("expanded", flags["preferred"], strong or flags["preferred"])
    try_one("expanded_clear", flags["clear"], strong or flags["clear"])
    try_one("expanded_full", flags["preferred"], strong or (full and flags["preferred"]))
    try_one(
        "extended",
        flags["preferred"] or flags["direct"],
        strong or flags["preferred"] or flags["direct"],
    )
    return flags, out
