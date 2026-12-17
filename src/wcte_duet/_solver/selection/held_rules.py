"""Restore plausible tracks using measured held-module evidence. Never move beam light."""

import numpy as np


def recover(F, b, W, cols):
    assert b
    add = W[:, cols]
    if not cols:
        return F, b
    assert np.min(F[:, 0] - add.sum(1)) >= -1.0e-8
    out = np.column_stack([F, add])
    out[:, 0] = np.maximum(0.0, F[:, 0] - add.sum(1))
    assert np.allclose(out.sum(1), 1.0, atol=1.0e-8, rtol=0.0) and np.array_equal(
        out[:, b], F[:, b]
    )
    return out, b
