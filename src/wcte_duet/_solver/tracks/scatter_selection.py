"""Optional P event-level flags for a fitted pion junction. Never merge or reassign light.
Inputs are the measured record from turn_precision.evaluate and the beam species.
"""

import numpy as np
from ..views.decay_view import decay


def decision(row, beam):
    flags = dict(
        use_spacing=True,
        above_seven=bool(row["turn"] >= np.deg2rad(7.0)),
        reject_smooth=bool(not row["continuous"] or row["radius2"] >= 2 * np.log(20.0)),
    )
    h = decay(row, beam)
    if h is None:
        return dict(
            **flags,
            max_angle=None,
            pstar=None,
            positive=None,
            above_limit=True,
            outside_shell=True,
            outside_decay=True,
            resolved_or_large=flags["reject_smooth"],
            outside_core=True,
        )
    # In the pion rest frame the muon momentum magnitude is p0. At maximum
    # lab deflection sin(alpha_max)=p0/(m_mu*gamma_pi*beta_pi). This follows by
    # maximizing p0 sin(t)/(gamma*(p0 cos(t)+beta E*)) over emission angle t.
    # The Cherenkov condition here ensures beta_pi exceeds p0/E*.
    beta = 1.0 / (1.344 * np.cos(row["theta_in"]))
    bg = beta / np.sqrt(1.0 - beta * beta)
    max_angle = np.arcsin(min(1.0, h["expected"] / (105.6583755 * bg)))
    outside = bool(row["turn"] > max_angle)
    # The energy/angle check is independent of the number of reconstructed groups.
    # The half-to-three-halves band is a sensitivity bracket, not a confidence band.
    shell = bool(h["above_half"])
    consistent = not outside and shell
    t = float(np.hypot(row["sigma"], row["optical"]))
    core = shell and row["turn"] + t < max_angle
    return dict(
        **flags,
        max_angle=float(max_angle),
        pstar=h["pstar"],
        positive=h["positive_energy"],
        above_limit=outside,
        outside_shell=not shell,
        outside_decay=not consistent,
        resolved_or_large=bool(flags["reject_smooth"] and not consistent),
        outside_core=bool(not core),
    )


def first_candidate(result, incoming_particle):
    if not result["first_turn_retained"] or not result["tests"]:
        return None
    edge = result["turns"][0]
    trial = result["tests"][0]
    if abs(edge["angle_deg"] - np.rad2deg(trial["turn"])) > 1.0e-6:
        return None
    if incoming_particle == "pion" and decay(trial, incoming_particle) is None:
        return None
    return decision(trial, incoming_particle)
