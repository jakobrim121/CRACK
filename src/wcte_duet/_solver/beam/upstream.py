"""Is a fitted port track already the downstream product? Rewind a
positive kinetic-energy step while holding the fitted later light fixed.
Every candidate joins the later path at its own interaction depth. The
no-step path is included in the angular scan. The local linearized
projection is intended for forward-going tracks, not large scatters.
"""

import numpy as np
from ..tracks.stitch_path import grids, solve, basis

PITCH = 7.9883


def predicted(beam, Y):
    U, e, R, L, full, rev, wall = grids(beam)
    X = basis(beam, Y)
    v = U @ np.sqrt(Y).astype("f")
    c = np.clip(v / np.maximum(0.01, e), np.sqrt(0.80), np.sqrt(1.2))
    val = 2 * v * c - e * c * c
    choices = []
    for k in np.argsort(-val)[:60]:
        if any(abs(R[k] - r) < 12.0 and abs(L[k] - l) < 8.0 for l, r in choices):
            continue
        choices.append((L[k], R[k]))
        if len(choices) == 3:
            break
    if not choices or max(l for l, r in choices) < 9.0:
        return
    tests = [solve(beam, Y, X, l, r) for l, r in choices]
    best = lambda: max(tests, key=lambda z: z[0]["score"])
    for h in (3.0, 1.5):
        a = best()[0]
        r = a["rg"]
        l = a["length"]
        for d in (-h, h):
            for t, w in [(l + d, r + d if l == r else r), (l, r + d)]:
                if 4.0 <= t <= min(wall, w) and w <= R.max():
                    tests.append(solve(beam, Y, X, t, w))
    return best()
