"""A visible arm in the unassigned photons can confirm an in-flight
interaction. The original standard and strict tags remain available.
The pure view also reevaluates any boundary that appears continuous.
One event per worker process. Pass charge in PE and time in ns.
"""

from .boundary_readouts import inspect
from ..selection.boundary_rules import join, merge
from ..beam.unbroken import one_event
from ..light.flux_cone import measure, accept
from ..selection.circle_rules import attach
from .entrance_readouts import view
import numpy as np


def confirm(prior, accepted):
    if prior is None:
        return None
    return dict(
        supported=bool(prior["supported"] or accepted), strict=prior["strict"], cone=bool(accepted)
    )


def extra(out, sp, times):
    pure = out["identity"]
    g = pure["groups"]
    b = pure["beam_column"]
    if sp == "muon" or not b or pure["count"] not in (1, 2) or out["time_choice"]["changed"]:
        return pure, None
    Z = out["diagnostics"]["base"]
    F = g["fractions"]
    for name in ("input_indices", "charges", "pmt_ids"):
        assert np.array_equal(g[name], Z["groups"][name])
    test = measure(Z, sp, times, F, b)
    if not test:
        return pure, None
    a, Y = test
    if not accept(a):
        return pure, a
    result = attach(F, b, Y, g["pmt_ids"])
    if not result:
        return pure, a
    A, t = result
    assert t == b and np.array_equal(A[:, 1:-1], F[:, 1:])
    return view(g, A, b), a


def apply_stage(out, sp, times_ns, automatic) -> None:
    out["distinct"], a = extra(out, sp, times_ns) if automatic else (out["identity"], None)
    out["extra_cone"] = out["identity"] is not out["distinct"]
    if automatic:
        with one_event():
            selected, action, note = inspect(out, sp, times_ns)
    else:
        selected, action, note = out["distinct"], None, {}
    extra_confirmed = out["extra_cone"] and action != "join"
    out.update(
        flux=selected,
        boundary_change=action,
        flux_tag=confirm(out["interval_tag"], extra_confirmed),
    )
    # Test the uninterrupted trajectory without the local veto as a
    # separate readout. Share the same fitted alternatives.
    out["smooth"] = selected
    if "paths" in note:
        j = join(note["paths"], out["time_choice"]["clusters"].get("late", {})).get("plain")
        if j is not None:
            raw = out["distinct"]
            g = raw["groups"]
            out["smooth"] = view(g, *merge(g["fractions"], raw["beam_column"], j))
    out["diagnostics"].update(extra_cone=a, boundary=note)
