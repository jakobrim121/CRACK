"""Residual-light timing comparisons for the binary in-flight question."""

from ..decay.pion_stop import measure
from ..selection.stop_rules import choices


def extend(previous, tests):
    if previous is None:
        return None
    early = bool(tests.get("narrow_large", False))
    broad = bool(tests.get("broad_large", False))
    return dict(
        supported=bool(previous["supported"] or early),
        strict=bool(previous["strict"] or early),
        conservative=bool(previous["conservative"] or (early and broad)),
        conservative_strict=bool(previous["conservative_strict"] or (early and broad)),
    )


def apply_stage(out, sp, times_ns) -> None:

    f = out["late_flight"]
    r = None
    if sp == "pion" and not all(f.values()):
        r = measure(out["diagnostics"]["base"], sp, times_ns)
    out["inflight"] = extend(f, choices(r[0]) if r else {})
    out["diagnostics"]["pion_release"] = r
