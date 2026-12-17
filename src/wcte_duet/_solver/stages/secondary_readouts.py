"""Fill an unoccupied first-secondary slot with a measured, finite light source.
Apply only after comparing known tracks with the electromagnetic hypotheses.
Preserve incident charge, all earlier groups and the separate binary tags.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..selection.fading_rules import decisions
from ..tracks.short_path import add
from ..views.incident_view import estimate_column


def candidates(beam, view, trial):
    if beam == "muon" or view["count"] != 1 or not trial:
        return {}
    note, Y = trial
    g = view["groups"]
    F = g["fractions"]
    b = view["beam_column"]
    d, proposals = decisions(note, beam, F, b, Y, g["pmt_ids"], g["charges"])
    new = proposals.get("fading_strong")
    if new is None:
        return {}
    G = add(F, new)
    assert np.array_equal(G[:, b], F[:, b])
    assert len(np.unique(g["pmt_ids"][new > 1.0e-10])) >= minimum_pmts()
    group = dict(
        g, fractions=G, shared_charge_pe=G * g["charges"][:, None], hard_labels=G.argmax(1)
    )
    v = dict(groups=group, beam_column=b, incident=estimate_column(group, b), count=2)
    choices = {"all": v}
    if not note["fading"]:
        choices["finite"] = v
    if not note["fading"] or min(note["trailing"], note["observed_low"]) >= minimum_pmts():
        choices["supported"] = v
    return choices


def apply_stage(out, sp, times_ns) -> None:
    from .paired_readouts import decide, channel, pulses
    from ..tracks.fading_track import measure as fading

    diag = out["diagnostics"]
    Z = diag["base"]
    F = out["trajectory"]
    b = F["beam_column"]
    prior = out["velocity_split"]
    pulse = pulses(Z, sp, times_ns) if b and not prior and sp != "muon" else None
    optical = channel(Z, sp, times_ns) if b and sp == "pion" else None
    result = decide(
        sp,
        F,
        out["views"]["inclusive"],
        Z["baseline"]["groups"]["fractions"],
        prior,
        pulse,
        optical[0] if optical else None,
        *diag["tests"],
        exact=True,
    )
    out.update(result)
    trial = fading(Z, sp, times_ns) if sp != "muon" and result["projectile"]["count"] == 1 else None
    latest = {}
    for key, view in result.items():
        choices = candidates(sp, view, trial)
        latest[key] = choices.get("supported", view.copy())
    out["secondary"] = latest["projectile"]
    out["secondary_leading"] = latest["leading"]
    diag.update(incident_pulses=pulse, projectile_search=optical, residual_search=trial)
