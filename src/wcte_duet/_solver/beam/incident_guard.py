"""Secondary estimate of charge from the incident trajectory. This keeps the input full partition."""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .beam_profile import response


def attribution(ids, charges, F, tag, particle):
    if not tag or particle == "muon":
        return
    templates, L, R, rev = response(particle)
    ix = rev[ids]
    n = templates.shape[0]
    if np.any(ix < 0):
        raise ValueError("Receiver absent from the survey")
    beam = F[:, tag]
    w = beam * np.minimum(charges, 2.0)
    target = np.bincount(ix, weights=w, minlength=n)
    if target.sum() <= 0:
        return
    # Locate the finite beam track by normalized overlap, including unlit PMTs.
    phi = np.sqrt(np.maximum(target / target.sum(), 0.0)).astype("f") @ templates
    i = int(np.argmax(phi))
    p = templates[:, i].astype(float) ** 2
    # Two physically different descriptions of unmodeled light. Diffuse fields
    # use all tubes. A second control uses the unassigned measured field.
    z = np.bincount(ix, weights=(1.0 - beam) * np.minimum(2.0, charges), minlength=n)
    iso = np.full(n, 1.0 / n)
    # Half a precision unit per receiver, the Jeffreys prior for multinomial intensities.
    ambient = (0.5 + z) / (0.5 * n + z.sum())
    f = 0.5 * (1.0 + np.cos(np.pi * (np.arange(32) + 0.5) / 32))
    result = []
    for bg in (iso, ambient):
        rate = (1.0 - f[:, None]) * p[ix] + f[:, None] * bg[ix]
        score = np.log(np.maximum(1.0e-30, rate)) @ w
        weight = np.exp(score - score.max())
        weight /= weight.sum()
        post = weight @ ((1.0 - f[:, None]) * p[ix] / np.maximum(1.0e-30, rate))
        # The two outputs are a posterior mean and a binary equal-loss assignment.
        # A projection that loses the required PMT support is discarded.
        for scale in (post, (post >= 0.5).astype(float)):
            value = beam * np.clip(scale, 0.0, 1.0)
            if len(set(ids[value > 1.0e-10])) < minimum_pmts():
                value = beam.copy()
            result.append(value)
    return np.stack(result), [float(phi[i]), float(L[i]), float(R[i])]
