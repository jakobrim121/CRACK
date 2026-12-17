"""Charge-only tests at an existing shared vertex. Never create a new group."""

import numpy as np
from math import fsum


def balanced(old, new, q):
    delta = new - old
    inc = np.maximum(delta, 0.0)
    dec = np.maximum(-delta, 0.0)
    want = fsum(q * inc)
    give = fsum(q * dec)
    if min(want, give) < 1.0e-8:
        return old.copy()
    return old + inc * min(1.0, give / want) - dec * min(1.0, want / give)
