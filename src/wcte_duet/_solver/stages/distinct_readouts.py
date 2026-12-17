"""Keep all incident assignments and event tags. Only unassigned light may
enter one extra hadronic group. Use one worker per simultaneous event.
"""

from contextlib import contextmanager
from copy import deepcopy
import numpy as np
from ..beam import unbroken


@contextmanager
def share():
    # The independent beam fit is conditional only on these measured arrays.
    # A private copy protects later tests from in-place updates to a note.
    original = unbroken._measure
    store = {}

    def packed(x):
        a = np.asarray(x)
        return a.dtype.str, a.shape, a.tobytes()

    def cached(Z, beam, times):
        if beam not in ("pion", "proton"):
            return original(Z, beam, times)
        g = Z["groups"]
        key = (beam, packed(g["pmt_ids"]), packed(g["charges"]))
        if key not in store:
            store[key] = original(Z, beam, times)
        return deepcopy(store[key])

    try:
        unbroken._measure = cached
        yield
    finally:
        unbroken._measure = original
