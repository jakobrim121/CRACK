"""Analytic first-scatter and particle views obtained from one optical search.
No truth labels or beam energy are consulted. The vertex is inferred independently.
"""

import numpy as np
from .views.bracket_view import split
from .views.incident_view import estimate_column
from .light.cascade_fit import measurements, interpret as checked_readout
from .views.isolated_view import apply as restore
from .light.residue_projection import project
from .light.photon_residue import proposal
from .beam.beam_balance import estimates as balance, apply as transfer

MODES = {
    "count_focus": "thinY",
    "pair_focus": "weakY",
    "inclusive": "inclusiveR",
    "profiled_count": "fullM",
    "protected": "protectM",
    "balanced": "doubleM",
    "wide": "hadronR",
}


def interpret(data, *, arrival=True):
    """Return all measured views. Column numbers belong only to the named view."""
    Z = data["base"]
    W = Z["baseline"]
    g = W["groups"]
    F = g["fractions"]
    t = W["beam_column"]
    default = checked_readout(data)
    other = checked_readout(data, mode="weakY")
    enabled = default["velocity_split"]
    first = Z["incident"]["fraction"] if Z["additional_first_turn"] else None
    left = data["move"][1] if enabled else None
    records, info = data["tests"]
    fields = list(zip(Z["secondary_evidence"], data["local"], data["checks"], strict=True))
    shifts = data.get("balance") if arrival and not enabled else None
    delta = shifts[1][:, shifts[0]["modes"].index("arrival")] if shifts else None
    views = {}
    for key, mode in MODES.items():
        if mode in ("thinY", "weakY", "inclusiveR"):
            result = {
                "thinY": default["hadron"],
                "weakY": other["hadron"],
                "inclusiveR": default["inclusive"],
            }[mode]
            U, j = result["groups"]["fractions"], result["beam_column"]
        else:
            if mode == "hadronR":
                U, j = restore(F, t, Z["secondary_evidence"], "restoreC")
                if first is not None:
                    U = split(U, j, first)
            else:
                U, j = project(F, t, fields, first, records, info, mode)
            if enabled:
                U = split(U, j, left)
        if delta is not None and np.any(delta):
            U = transfer(U, j, delta)
        assert np.isfinite(U).all() and U.min(initial=0.0) >= -1.0e-9
        assert np.allclose(U.sum(1), 1.0, rtol=0.0, atol=1.0e-9)
        h = dict(
            g, fractions=U, shared_charge_pe=U * g["charges"][:, None], hard_labels=U.argmax(1)
        )
        views[key] = dict(
            groups=h, count=U.shape[1] - 1, beam_column=j, incident=estimate_column(h, j)
        )
        if key == "count_focus":
            beam = U[:, j] if j else None
        elif j:
            assert np.array_equal(beam, U[:, j])
        else:
            assert beam is None

    def describe(item):
        if item is None:
            return None
        d = dict(item)
        if d["source"] in ("loss", "transport"):
            d.pop("hadron_columns", None)
            d["columns_by_view"] = {
                name: (v["beam_column"], v["count"]) for name, v in views.items()
            }
        return d

    return dict(
        views=views,
        incident=views["inclusive"]["incident"],
        first_vertex=describe(default["first_vertex"]),
        candidate=describe(default["candidate"]),
        geometry_q=W.get("geometry_q"),
        velocity_split=enabled,
        arrival_transfer=bool(delta is not None and np.any(delta)),
        conversion=info,
    )


def initial_views(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    pmt_id_space="wcte",
    event_id=0,
    prompt_window_ns=None,
):
    from .vertices.interaction_fit import fit_hits as run

    Z = run(
        pmt_ids,
        charges_pe,
        times_ns,
        incoming_particle=incoming_particle,
        pmt_id_space=pmt_id_space,
        event_id=event_id,
        prompt_window_ns=prompt_window_ns,
        estimate=True,
    )
    data = measurements(Z, incoming_particle, times_ns, conversions=False, velocity=True)
    data["tests"] = proposal(Z, incoming_particle)
    data["balance"] = balance(Z, incoming_particle, times_ns)
    result = interpret(data, arrival=True)
    result["diagnostics"] = data
    return result
