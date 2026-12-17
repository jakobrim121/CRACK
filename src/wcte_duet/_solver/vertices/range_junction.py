"""Alternate proton branch with a fresh comparison over natural water ranges."""

from ..views.flexible_view import refine, rules
from ..views.junction_view import assemble, evidence
from .first_junction import first_vertex


def combine(W, rows, candidate, rule="newK"):
    if rule not in ("newK", "weightedK", "localizedK", "verifiedK", "stableK"):
        raise ValueError(rule)
    opt, left = candidate if candidate else (None, None)
    active = bool(opt and rules(opt)[rule])
    pair = (left, opt["chosen"]) if active else None
    result = assemble(W, rows, pair)
    assert bool(result["additional_first_turn"]) == active
    return dict(result, grouping_rule=rule, range_tests=rules(opt) if opt else {}, range_scan=opt)


def finalize(W, beam, times, rule="newK"):
    out = combine(W, evidence(W, beam, times), refine(W, beam), rule)
    return dict(out, first_vertex=first_vertex(out, beam))
