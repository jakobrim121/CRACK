"""Independent binary tag diagnostics from measured charge. No count is changed."""

import numpy as np


def observed(g, b):
    ids = g["pmt_ids"]
    q = g["charges"]
    F = g["fractions"]
    B = F[:, b] if b else np.zeros(len(q))
    other = 1.0 - B
    w = np.minimum(q, 2.0)

    def stats(x):
        return dict(raw=float(q @ x), mass=float(w @ x), variance=float((w**2) @ (x * x)))

    total = stats(np.ones(len(q)))
    inbeam = stats(B)
    return dict(
        total=total["raw"],
        inc=inbeam["raw"],
        mass=total["mass"],
        cap=inbeam["mass"],
        raw2=float(q @ q),
        cap2=float(w @ w),
        sites=len(np.unique(ids[q > 0])),
        outer_sites=len(np.unique(ids[(q > 0) & (other > 0.5)])),
        beam_tag=bool(b),
    )
