"""Independent binary indication of an early interruption.
Units cm and measured photoelectrons on the existing calibrated PE scale.
No terminal process, capture or source information is available to this rule.
"""

PITCH = 7.9883


def early(s):
    if not s:
        return False
    return bool(
        s["length"] <= 3.0 * PITCH
        and s["agreement"] < 0.5
        and s["old"] > max(15.0, 2.0 * s["charge"])
    )


def update(beam, previous, s):
    if beam == "muon":
        return
    claim = early(s)
    return dict(
        supported=bool(previous["supported"] or claim),
        strict=bool(previous["strict"] or claim),
        early=claim,
    )
