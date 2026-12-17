"""Re-evaluate which existing column begins at the port.
The number of groups and all assigned fractions remain unchanged.
"""

from ..beam.entry_order import rank
from ..selection.identity_rules import choose
from .entrance_readouts import view


def apply_stage(out, sp, times_ns) -> None:
    base = out["connected"]
    g = base["groups"]
    b = base["beam_column"]
    F = g["fractions"]
    out["identity"] = base
    out["retagged"] = False
    if (
        sp == "muon"
        or not b
        or F.shape[1] < 3
        or out["time_choice"]["changed"]
        or g is not out["entrance"]["groups"]
    ):
        return
    rows = rank(g, F, sp, times_ns)
    trial = choose(dict(rows=rows, tag=b))
    if "id_clear" in trial:
        out["identity"] = view(g, F, trial["id_clear"])
        out["retagged"] = True
    out["diagnostics"]["ordering"] = rows
