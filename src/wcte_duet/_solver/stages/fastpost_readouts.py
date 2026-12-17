"""Reuse identical neutral-pion calculations only within the current event."""

from contextlib import contextmanager
from copy import deepcopy
import numpy as np
from ..fit_scope import replace_attribute
from ..light import sphere_light as sphere


def bits(x):
    a = np.asarray(x)
    return a.dtype.str, a.shape, a.strides, a.tobytes(order="C")


def wrap(f):
    store = {}

    def probed(R, *args):
        k = (tuple(bits(a) for a in R), tuple(bits(a) for a in args))
        if k in store:
            return deepcopy(store[k])
        h = f(R, *args)
        store[k] = deepcopy(h)
        return h

    return probed


@contextmanager
def identical():
    with (
        replace_attribute(sphere, "individual", wrap(sphere.individual)),
        replace_attribute(sphere, "track", wrap(sphere.track)),
    ):
        yield
