"""In-flight decision with a separate proton residual-light test.
This add-on does not alter vertex, angle, ring or charge reconstructions.
"""

from ..decay.delayed_vertex import measure
from ..selection.delayed_rules import tests


def extend(flags, opt):
    if flags is None:
        return None
    fast = bool(opt.get("outside_source", False))
    quiet = bool(opt.get("unclaimed_above", False))
    return dict(
        supported=bool(flags["supported"] or fast),
        strict=bool(flags["strict"] or fast),
        conservative=bool(flags["supported"] or quiet),
        conservative_strict=bool(flags["strict"] or quiet),
    )


def apply_stage(out, sp, times_ns) -> None:

    f = out["flight"]
    r = None
    if sp == "proton" and not (f["supported"] and f["strict"]):
        r = measure(out["diagnostics"]["base"], sp, times_ns)
    out["late_flight"] = extend(f, tests(r[0]) if r else {})
    out["diagnostics"]["late_light"] = r
