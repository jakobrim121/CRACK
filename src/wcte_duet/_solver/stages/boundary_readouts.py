"""First-boundary checks on the measured hadronic assignment.
The public output still includes 'distinct', interval tags and inclusive groups.
One process per simultaneous call. Never reuse the cached event across calls.
"""

from .entrance_readouts import view
from ..tracks.pulse_kink import measure as impulse
from ..beam.intact_path import compare, eligible
from ..tracks.abrupt_path import initial
from ..beam.single_path import measure as candidate
from ..selection.boundary_rules import join, trim, delayed, merge, release
from ..selection.unify_rules import decisions
from ..selection.truncation_rules import choose


def check_join(Z, sp, times, F, b, late):
    if delayed(late) or F.shape[1] < 3:
        return [], None
    r = candidate(Z, sp, times, F, b)
    if not r:
        return [], None
    todo = [z for z in r[0]["rows"] if eligible(z) and "unify_raw" in decisions(z)]
    if not todo:
        return [], None
    inv = initial(Z, sp, times)
    if not inv:
        return [], None
    g = Z["groups"]
    rows = []
    for z in todo:
        H = F.copy()
        H[:, b] += H[:, z["j"]]
        H[:, z["j"]] = 0.0
        proposal = dict(z, depth=z["at_depth"])
        out = compare(sp, g["charges"], g["pmt_ids"], F[:, b], proposal, H, b, inv[0])
        if not out:
            continue
        val, W = out
        block = dict(z)
        for key, item in val.items():
            for a, v in item.items():
                block["check_" + key + "_" + a] = v
        rows.append(block)
    return rows, join(rows, late).get("local")


def inspect(out, sp, times):
    pure = out["distinct"]
    g = pure["groups"]
    b = pure["beam_column"]
    tag = out["interval_tag"]
    if not tag or not b or out["time_choice"]["changed"]:
        return pure, None, {}
    Z = out["diagnostics"]["base"]
    F = g["fractions"]
    note = {}
    late = out["time_choice"]["clusters"].get("late", {})
    rows, j = check_join(Z, sp, times, F, b, late)
    if rows:
        note["paths"] = rows
    if j is not None:
        X, a = merge(F, b, j)
        return view(g, X, a), "join", note
    if tag["supported"]:
        sol = impulse(Z, sp, times, F, b)
        if sol and sol[1] is not None:
            r, Y = sol
            r["beam"] = sp
            if choose(r).get("excess"):
                inv = initial(Z, sp, times)
                if inv:
                    cut = inv[0]["cut"]["length"]
                    full = inv[0]["full"]["length"]
                    note.update(kink=r, cut=cut, full=full)
                    if trim(r, tag, cut, full).get("either"):
                        p = release(F, b, Y[:, 0], g["pmt_ids"])
                        if p:
                            return view(g, *p), "shorten", note
    return pure, None, note
