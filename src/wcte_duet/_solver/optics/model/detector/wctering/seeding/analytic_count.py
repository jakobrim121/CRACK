"""Compare fitted optical cones with the diffuse-only hypothesis on the same active PMTs."""

import numpy as np

from wcte_duet._solver.optics.counting import (
    optical_sources_resolved,
    track_counting,
)


def eligible(fit, count, ids, inverse, charge):
    from wcte_duet._solver.optics.model.calibrated_response.readout import (
        observation,
    )

    if not optical_sources_resolved(fit["axes"], fit["vertices"]):
        return False
    if not np.isfinite(fit["ll"]) or not np.isfinite(fit["posterior"]).all():
        return False
    if set(fit["labels"]) - {0} != set(range(1, count + 1)):
        return False
    obs = observation(charge)
    for fraction in fit["posterior"][1:]:
        missing = np.ones(len(ids))
        np.multiply.at(missing, inverse, obs.no_source(charge, np.clip(fraction, 0.0, 1.0)))
        if (1.0 - missing).sum() < track_counting.get().min_track_pmts:
            return False
    return True
