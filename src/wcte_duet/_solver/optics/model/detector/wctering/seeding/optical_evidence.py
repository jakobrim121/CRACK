"""Detector-only evidence from independently optimized optical hypotheses.

All cones and mixture amplitudes are fitted within the event. The optional
counter may learn how to interpret these physical diagnostics; this module
does not consume truth or source metadata. Conditional capped-charge
likelihood differences are evidence features, not Wilks significances.
"""

import numpy as np
from .optical_seed_fit import seeds, _admissible
from .geometry import wcte_contains_vertex
from wcte_duet._solver.optics.counting import track_counting

SCHEMA = "wcte-optimized-optical-evidence-v1"


def fit_bank(ids, positions, charges, times, diagnostics, *, optimizer):
    """Optimize each multiplicity regardless of the earlier counter decision."""
    bank = {}
    summaries = {}
    if len(ids) < max(12, track_counting.get().min_unique_pmts):
        return bank, summaries
    for k in [1, 2, 3]:
        candidates = []
        for family in ["legacy", "circle", "independent"]:
            seed = seeds(diagnostics, k, positions, charges, family)
            if seed is None or any(
                not wcte_contains_vertex(r["vertex"], tolerance_mm=1e-5) for r in seed
            ):
                continue
            r = optimizer(ids, positions, charges, times, seed, maxiter=75)
            r["family"] = family
            if np.isfinite(r["ll"]) and np.all(np.isfinite(r["posterior"])):
                candidates.append(r)
        if not candidates:
            continue
        # Count evidence retains collapsed optima as evidence against that K.
        best = max(candidates, key=lambda r: r["ll"])
        if not best["converged"]:
            r = optimizer(
                ids,
                positions,
                charges,
                times,
                best["seed"],
                maxiter=150,
                _initial_parameters=best["parameters"],
            )
            if r["ll"] >= best["ll"]:
                r["family"] = best["family"]
                best = r
        bank[k] = best
        summaries[k] = dict(
            candidate_ll=[r["ll"] for r in candidates],
            admissible_count=sum(_admissible(r, k, len(ids)) for r in candidates),
            _candidates=candidates,
        )
    return bank, summaries
