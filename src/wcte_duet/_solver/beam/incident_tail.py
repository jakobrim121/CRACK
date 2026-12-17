"""One-sided checks for light that is incompatible with the incident trajectory.
The test uses eight nearby receiver directions to protect the edge of the incident field.
"""

from wcte_duet.settings import minimum_pmts
from functools import lru_cache
import numpy as np
from .beam_profile import response
from .incident_guard import attribution as compute


@lru_cache(2)
def physical(particle):
    from .. import detector_profile

    if detector_profile.is_data():
        from scipy.spatial import cKDTree

        tab = detector_profile.tubes()
        pts = tab[:, 3:6] - [0.0, -42.476249695, -134.8763]
        D = np.linalg.norm(pts, axis=1)
        sph = pts / np.maximum(D[:, None], 1.0e-12)
        t = cKDTree(sph)
        dist, idx = t.query(sph, k=min(8, len(sph)))
        return idx
    from ..survey_lookup import lookup

    return lookup()["directions"]


def attribution(ids, charges, F, tag, particle):
    if not tag or particle == "muon":
        return
    pre = compute(ids, charges, F, tag, particle)
    if pre is None:
        return
    vals, (aff, L, R) = pre
    beam = F[:, tag]
    w = np.minimum(charges, 2.0) * beam
    grid, l, r, rev = response(particle)
    ix = rev[ids]
    # Test the component that both background descriptions favour rejecting.
    post = np.divide(
        np.maximum(vals[0], vals[2]), beam, out=np.ones(len(ids)), where=beam > 1.0e-12
    )
    # Require posterior background odds exceeding 19:1. Suppress only the
    # attributed part of this group, never move light from another fitted track.
    strong = post < 0.05
    # Check for a local cluster against the field of a genuinely isolated primary
    # whose low-intensity secondary light is poorly predicted by the model.
    near = physical(particle)[ix]
    weight = np.bincount(ix, weights=w * strong, minlength=len(grid))
    around = (weight[near] > 0).sum(1)
    # Retain light near any of the next two depth steps for the same initial range.
    # Use the eight nearest directions from the port, including the current PMT.
    modes = np.where((l >= L) & (l <= L + 8.0) & (r == R))[0]
    density = np.maximum(0.0, grid[:, modes].astype(float) ** 2).max(1)
    inside = density[near].max(1) * len(grid) >= 1.0
    isolated = strong & ~inside
    in_patch = strong & (around >= 3)
    supported = len(set(ids[in_patch])) >= minimum_pmts()
    result = []
    for drop in (strong, isolated, in_patch, in_patch & isolated & supported):
        col = np.where(drop, 0.0, beam)
        if len(set(ids[col > 1.0e-10])) < minimum_pmts():
            col = beam.copy()
        result.append(col)
    return np.stack(result), [aff, L, R]
