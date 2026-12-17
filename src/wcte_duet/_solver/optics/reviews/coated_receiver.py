"""Deterministic Cherenkov-cone quadrature through the surveyed mPMT modules."""

import math
import numpy as np
from numba import njit
from .trace_modules import intersect


def hierarchy(centers, axes):
    c = 235.0 / 347.0
    sin = math.sqrt(1.0 - c * c)

    def high(a):
        return np.where(a >= c, 1.0, c * a + sin * np.sqrt(np.maximum(0.0, 1.0 - a * a)))

    lo = centers - 347.0 * high(-axes) - 0.001
    hi = centers + 347.0 * high(axes) + 0.001
    boxes = []
    children = []

    def branch(index):
        j = len(boxes)
        boxes.append([lo[index].min(axis=0), hi[index].max(axis=0)])
        children.append([-1, -1, -1])
        if len(index) == 1:
            children[j][2] = int(index[0])
            return j
        axis = np.argmax(np.ptp(centers[index], axis=0))
        ii = index[np.argsort(centers[index, axis])]
        half = len(ii) // 2
        left = branch(ii[:half])
        right = branch(ii[half:])
        children[j][:2] = [left, right]
        return j

    branch(np.arange(len(centers)))
    return np.ascontiguousarray(boxes), np.array(children)


@njit(cache=True)
def first_dome(s, v, boxes, children, dome, normal):
    stack = np.empty(32, np.int64)
    stack[0] = 0
    n = 1
    best = 1.0e20
    chosen = -1
    inv = np.empty(3)
    for k in range(3):
        inv[k] = 1.0 / v[k] if abs(v[k]) > 1.0e-18 else math.copysign(1.0e18, v[k])
    while n:
        n -= 1
        j = stack[n]
        start = 0.0
        stop = best
        for h in range(3):
            a = (boxes[j, 0, h] - s[h]) * inv[h]
            b = (boxes[j, 1, h] - s[h]) * inv[h]
            start = max(start, min(a, b))
            stop = min(stop, max(a, b))
        if stop < start:
            continue
        m = children[j, 2]
        if m < 0:
            stack[n] = children[j, 0]
            stack[n + 1] = children[j, 1]
            n += 2
        else:
            z = intersect(s, v, dome[m], 347.0)
            if z > 0.0 and z < best and (s + z * v - dome[m]) @ normal[m] >= 235.0:
                chosen = m
                best = z
    return chosen, best
