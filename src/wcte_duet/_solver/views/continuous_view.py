"""A charge-conserving readout of Geometry D. Preserve the smooth-trajectory decision."""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks.reconstructed_turns import candidates


def review(ids, F, info, raw, tag, timed=None, records=None, protect="beam"):
    """Given grouped and pre-grouping fractions, return an alternative grouping.
    No truth is used. None for timing or records disables that component.
    """
    n = F.shape[1] - 1
    b = info["beam_column"]
    indices = list(range(n + 1))
    pool = indices.copy()
    rows = candidates(info, n)
    if not b:
        return dict(
            fractions=F, beam_column=b, count=n, turns=[], restored=False, timed=False, removed=[]
        )
    if records is not None:
        for z in records:
            j = z["column"]
            if j != b and z["prior"] == "?" and min(z["lobe"], z["halo"]) < 0:
                pool[j] = 0
    dropped = [j for j in indices[1:] if pool[j] == 0]
    restored = 0
    if protect:
        assert protect in ("beam", "all")
        # Undo a late optical reopening, without touching a separate
        # fitted edge. Reproduce the grouping's column indices first.
        col = info.get("split")
        if col and (protect == "all" or col == info["beam_before"]):
            labels = info["labels"]
            v = info["beam_before"]
            ix = [0] + [j for j, c in enumerate(labels, 1) if c != "e" or j == v]
            if len(ix) == n + 1 and col in ix and col + 1 in ix:
                j = ix.index(col)
                k = ix.index(col + 1)
                if pool[j] and pool[k]:
                    assert j != k and k != b
                    pool[k] = j
                    restored = j
    kept = list(dict.fromkeys(pool))
    dest = [kept.index(p) for p in pool]
    G = (
        F.copy()
        if len(kept) == len(pool)
        else np.column_stack([F[:, np.array(pool) == j].sum(1) for j in kept])
    )
    j = dest[b]
    fit = False
    if timed is not None and tag and np.allclose(G[:, j], raw[:, tag], rtol=0, atol=1.0e-10):
        # The incoming timing correction may only draw on unassigned charge.
        back = G[:, 0] + G[:, j] - timed
        if (
            np.min(back, initial=0.0) >= -1.0e-10
            and len(np.unique(ids[timed > 1.0e-10])) >= minimum_pmts()
        ):
            G[:, j] = timed
            G[:, 0] = np.maximum(0.0, back)
            fit = True
    assert np.allclose(G.sum(1), 1.0, atol=1.0e-9, rtol=0) and G.min(initial=0.0) >= -1.0e-10
    turns = [
        dict(z, left=j, right=dest[z["right"]]) for z in rows if dest[z["right"]] not in (0, j)
    ]
    return dict(
        fractions=G,
        beam_column=j,
        count=G.shape[1] - 1,
        turns=turns,
        restored=bool(restored),
        timed=fit,
        removed=dropped,
    )


def finish(grouped, detail, raw, times_ns, incoming_particle):
    """Build Geometry E from a Geometry D result, before reporting any scores."""
    info = detail["rims"]
    b = info["beam_column"]
    orig = detail["primary"]["beam_column"]
    ids = grouped["pmt_ids"]
    q = grouped["charges"]
    F = grouped["fractions"]
    B = raw["fractions"]
    for k in ("input_indices", "pmt_ids", "charges"):
        assert np.array_equal(raw[k], grouped[k])
    if incoming_particle == "muon":
        return dict(
            count=F.shape[1] - 1,
            groups=grouped,
            incident=None,
            turns=[],
            endpoint_estimates=None,
            restored=False,
            timed=False,
            removed=[],
            source_records=[],
            beam_column=None,
        )
    from ..light.angular_source import evidence
    from ..beam.incident_products import estimates
    from .incident_view import estimate_column

    records = evidence(ids, q, F, b, incoming_particle, info)
    t = np.asarray(times_ns)[raw["input_indices"]]
    aux = estimates(ids, q, t, B, orig, incoming_particle)
    timed, endpoints = aux if aux else (None, None)
    result = review(ids, F, info, B, orig, timed, records, protect="all")
    fractions = result.pop("fractions")
    grouped = dict(
        grouped,
        fractions=fractions,
        hard_labels=fractions.argmax(1),
        shared_charge_pe=q[:, None] * fractions,
    )
    return dict(
        result,
        groups=grouped,
        incident=estimate_column(grouped, result["beam_column"]),
        endpoint_estimates=endpoints,
        source_records=records,
    )
