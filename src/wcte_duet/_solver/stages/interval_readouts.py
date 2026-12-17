"""Support for primary in-flight interactions from continued trajectories.
Retain both previous partitions and trajectory decisions for comparison.
No association of capture light alone with an in-flight interaction.
"""

from ..tracks.abrupt_path import measure
from ..selection.abrupt_rules import tests


def decision(prior, options):
    if not prior:
        return
    end = bool(options.get("early"))
    turn = bool(options.get("clean"))
    strong = bool(options.get("missing") or options.get("strict"))
    strict = prior["strict"] or strong
    return dict(
        supported=bool(prior["supported"] or strict or end or turn),
        strict=bool(strict),
        early=end,
        confirmed=turn,
        strong=strong,
    )


def apply_stage(out, sp, times_ns, automatic) -> None:
    prior = out["window_tag"]
    t = None
    options = {}
    if prior and not prior["strict"] and not out["time_choice"]["changed"] and automatic:
        trial = measure(out["diagnostics"]["base"], sp, times_ns)
        if trial:
            t = trial[0]
            options = tests(t, out["identity"]["count"], sp)
    out["interval_tag"] = decision(prior, options)
    out["diagnostics"]["trajectory_interval"] = t
