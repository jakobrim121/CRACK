"""Observed-light comparisons between a leading pion and a displaced shower.
Output two secondary hypotheses with identical, charge-preserving beam light.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..views.incident_view import estimate_column
from ..light.exchange_light import exchange, apply
from ..selection.projectile_rule import project
from ..selection.held_rules import recover
from ..light.sparse_light import measure as pulses  # noqa: F401 (re-export)
from ..tracks.channel_track import measure as channel  # noqa: F401 (re-export)

MODES = {"projectile": "pion_core", "leading": "pion"}


def decide(beam, view, inclusive, W, prior, pulse, optical, r, info, *, exact=False):
    g = view["groups"]
    F = g["fractions"]
    b = view["beam_column"]
    I = inclusive["groups"]["fractions"]
    j = inclusive["beam_column"]
    if not b or not j or beam == "muon":
        return {k: view.copy() for k in MODES}
    assert np.array_equal(g["pmt_ids"], inclusive["groups"]["pmt_ids"])
    q = g["charges"]
    ids = g["pmt_ids"]
    direct = {}
    if beam == "pion" and optical:
        direct = project(beam, optical, r, info, F, b, W)
    A = F
    if not prior and pulse and np.max(I[:, j] - F[:, b]) <= 1.0e-9:
        d = exchange(*pulse, F, b, ids, q, I[:, 0], exact=exact)
        v = d.get("exchange_spatial_weighted")
        if v is not None:
            A, _ = apply(F, b, v)
    results = {}
    for label, key in MODES.items():
        chosen = direct.get("projectile_" + key, [])
        G, t = recover(A, b, W, chosen)
        assert t == b and np.isfinite(G).all() and G.min(initial=0.0) >= -1.0e-9
        assert np.allclose(G.sum(1), 1.0, rtol=0.0, atol=1.0e-9)
        assert abs(q @ (G[:, t] - F[:, b])) < 1.0e-7
        assert all(len(np.unique(ids[u > 1.0e-10])) >= minimum_pmts() for u in G[:, 1:].T)
        h = dict(g, fractions=G, shared_charge_pe=G * q[:, None], hard_labels=G.argmax(1))
        results[label] = dict(
            groups=h, beam_column=t, count=G.shape[1] - 1, incident=estimate_column(h, t)
        )
    return results
