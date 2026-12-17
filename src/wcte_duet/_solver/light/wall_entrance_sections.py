"""Split the original pair of quadrature rates into its physically illuminated parts."""

import numpy as np


def redistribute(r, g, left, right, wall, R, T):
    from ..optics.reviews.indirect_light import survey, returned

    if not wall:
        return R, T, [left, right]
    if len(wall) != 2 or wall[0] + 1 != wall[1] or "_unreflected_parent" not in r:
        return
    parent = r["_unreflected_parent"]
    t = parent["_template"]
    I = parent["_rates"]
    if max(g) >= I.shape[1]:
        return
    epochs = t.center + np.asarray(parent["clocks"])[t.time_groups]
    mod, law = survey()
    if len(I) != len(mod):
        return
    lights = []
    moments = []
    for cols in [left, right]:
        W, A, B = returned(mod, law, I, epochs, cols)
        lights.append(W)
        moments.append(0.5 * (A + B))
    W, A, B = returned(mod, law, I, epochs, g)
    assert np.allclose(W, lights[0] + lights[1], atol=1.0e-12, rtol=1.0e-10)
    mass = lights[0] / np.maximum(1.0e-40, W)
    # Preserve illumination by each arc across the symmetric two-time
    # approximation. Match its first moment if nonnegative weights allow.
    late = 2.0 * mass * (moments[0] - A) / np.maximum(1.0e-20, B - A)
    late = np.where(
        B - A < 1.0e-9,
        mass,
        np.clip(late, np.maximum(0.0, 2.0 * mass - 1.0), np.minimum(1.0, 2.0 * mass)),
    )
    take = np.clip(np.column_stack([2.0 * mass - late, late]), 0.0, 1.0)
    other = R[:, wall] * (1.0 - take)
    U = np.column_stack([R, other])
    U[:, wall] *= take
    V = np.column_stack([T, T[:, np.array(wall) - 1]])
    assert np.allclose(U.sum(1), R.sum(1), atol=1.0e-12, rtol=1.0e-12)
    return U, V, [left + wall, right + [R.shape[1], R.shape[1] + 1]]
