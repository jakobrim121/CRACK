"""Measured charged daughters, the incident light, and an independent
in-flight decision. Retain all original inclusive and hadronic outputs.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..views.incident_view import estimate_column
from ..tracks.parallax_track import measure as survey
from ..selection.parallax_rules import candidates, apply
from ..beam.port_contrast import measure as incoming
from ..beam.port_flight import update
from ..beam.anchor_light import measure as challenge
from ..selection.anchor_rules import decisions as alternatives
from ..tracks.departure import measure as earlier
from ..selection.departure_rules import decisions as earlier_options


def view(g, x, b):
    assert np.isfinite(x).all() and x.min(initial=0.0) >= -1.0e-8
    assert np.allclose(x.sum(1), 1.0, atol=1.0e-8, rtol=0.0)
    assert all(len(np.unique(g["pmt_ids"][v > 1.0e-10])) >= minimum_pmts() for v in x[:, 1:].T)
    h = dict(g, fractions=x, hard_labels=x.argmax(1), shared_charge_pe=g["charges"][:, None] * x)
    return dict(count=x.shape[1] - 1, beam_column=b, incident=estimate_column(h, b), groups=h)


def apex(sp, g, b, W, test, links):
    F = g["fractions"]
    if not b or not test or sp == "muon":
        return view(g, F, b)
    options = candidates(F, b, W, test[0], sp, links)
    if "parallax_signal_pion" in options:
        F, t = apply(F, b, W, *options["parallax_signal_pion"])
        assert t == b and np.array_equal(F[:, t], g["fractions"][:, b])
    return view(g, F, b)


def first(g, b, trial, policy):
    if not trial:
        return {}, {}
    f = g["fractions"]
    tag, options = policy(*trial, f, b, g["pmt_ids"], g["charges"])
    return tag, options


def select(g, b, options, name):
    if name not in options:
        return view(g, g["fractions"], b)
    F, t, side = options[name]
    assert t == b and side in ("add", "release")
    h = g["fractions"]
    assert np.array_equal(h[:, 1:b], F[:, 1:b]) and np.array_equal(
        h[:, b + 1 :], F[:, b + 1 : h.shape[1]]
    )
    return view(g, F, b)


def apply_stage(out, sp, times_ns) -> None:

    diag = out["diagnostics"]
    Z = diag["base"]
    W = Z["baseline"]["groups"]["fractions"]
    b = out["secondary"]["beam_column"]
    test = survey(Z, sp, times_ns) if b else None
    default = apex(sp, out["secondary"]["groups"], b, W, test, Z["secondary_evidence"])
    out["apex"] = default
    short = incoming(Z, sp, times_ns)
    out["entrance_tag"] = update(sp, out["trajectory_tag"], short[0] if short else None)
    g = default["groups"]
    F = g["fractions"]
    pack = challenge(Z, sp, times_ns, F, b, short) if b and short else None
    tag, opts = first(g, b, pack, alternatives)
    prev = earlier(Z, sp, times_ns, F, b, short) if b and short else None
    tag0, old = first(g, b, prev, earlier_options)
    out["entrance_short"] = select(g, b, old, "depart_direct")
    out["entrance"] = select(g, b, opts, "anchor_protected")
    diag.update(
        entrance_light=short, entrance_secondary=test, entrance_source=pack, entrance_prior=prev
    )
