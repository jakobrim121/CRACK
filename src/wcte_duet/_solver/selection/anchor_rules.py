"""An early endpoint and a second-source test based on measured charge only.
All changes to the beam respect pre-existing outgoing groups.
"""

from wcte_duet.settings import minimum_pmts
from .departure_rules import checks
from ..light.exchange_light import apply
import numpy as np


def decisions(note, Y, F, b, ids, q):
    s = Y[:, 0]
    B = F[:, b]
    assert b == note["tag"]
    assert max(s - B - F[:, 0]) < 1.0e-8 and s.min() >= -1.0e-10
    fields = checks(note)
    rest = np.maximum(0.0, B - s)
    G, _ = apply(F, b, s)
    expected = note["expected"]
    error = note["err"]
    enough = expected >= minimum_pmts()
    secure = expected - 1.645 * error >= minimum_pmts()
    stable = note["stable"]
    close = note["short"]
    wrong = note["prior"] < 0.5
    origin = note["old_agree"] < 0.5
    partial = note["available"] >= 0.75
    bright = note["charge"] <= note["old"] + 2.0 * np.sqrt(
        1.0 + 1.2 * note["charge"] + (0.15 * note["charge"]) ** 2
    )
    over = note["pull"] > 2.0
    proposed = note["need"] > np.log(19.0) and note["corroborated"] > 0.0
    prompt = note["lower"] >= minimum_pmts()
    double = note["residual"] - 1.645 * note["sigma"] >= minimum_pmts()
    ok = (
        note["residual"] >= minimum_pmts() and len(np.unique(ids[rest > 1.0e-10])) >= minimum_pmts()
    )
    full = expected >= 30.0
    if ok:
        V = np.column_stack([G, rest])
        V[:, 0] -= rest
        assert V.min() > -1.0e-8 and np.allclose(V.sum(1), 1.0, atol=1.0e-8, rtol=0.0)

    direct = fields["direct"]
    path = fields["preferred"]
    either = direct or path
    veto = fields["against"]
    support = fields["supported"]
    candidates = {}

    def put(label, allow, split, *, required=False):
        if not allow:
            return
        add = ok and split
        if required and not add:
            return
        candidates["anchor_" + label] = (V if add else G, b, "add" if add else "release")

    short = stable and close and wrong
    test = stable and wrong and bright
    joint = stable and wrong and (bright or close)
    common = test and close and origin
    protected = joint and partial and origin
    kinematic = joint and proposed and partial
    select = short and bright and partial
    flags = dict(
        above=enough,
        secure=secure,
        whole=partial,
        simultaneous=protected,
        bright=bright,
        double=double,
    )
    for name, accept in [
        ("short", short),
        ("joint", joint),
        ("common", common),
        ("select", select),
        ("protected", protected),
        ("excess", test and over),
        ("bright", test),
        ("kinematic", kinematic),
        ("wide", stable and wrong),
        ("available", joint and partial),
        ("compatible", test and origin and partial),
        ("unsteady", close and wrong and bright and note["independent"]),
    ]:
        put(name, accept and secure, either)
        put(name + "_loose", accept and enough, either)
    for name, visible in [("strong", secure), ("double", full), ("lower", prompt)]:
        put(name, protected and visible, either)
        put(name + "_open", protected and visible, not veto)
        put(name + "_charged", protected and visible, path)
        put(name + "_all", protected and visible, True)
    put("release", protected and secure, False)
    put("full", protected and secure and double, either)
    put("early", select and secure and double, either)
    put("body", protected and secure and (veto or path), path)
    put("unanimous", protected and secure and (veto or support), support)
    put("track", protected and secure, either, required=True)
    put("clear", protected and secure and fields["clear"], True, required=True)
    put("all", short and enough, True)
    put("raw", short and enough, False)
    return flags, candidates
