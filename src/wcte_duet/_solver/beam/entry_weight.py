"""An entrance ray can share a ring with diffuse returns or other tracks.
Fit its measured light at the entrance, then project onto direct and local
components. Keep every assigned secondary and the total in-flight tag.
"""

from .entry_projection import project
from .entry_comparison import measure as propose
from ..selection.entrycomp_rules import options as compare
from .unbroken import one_event
import numpy as np


def measure(Z, beam, times, F, b):
    if beam == "muon" or not len(F):
        return
    g = Z["groups"]
    ids = g["pmt_ids"]
    with one_event():
        candidate = propose(Z, beam, times, F, b)
        # union_primary depends only on the measured entrance evidence.
        decision = (
            compare(candidate[0], F, b, candidate[1], ids, False).get("union_primary")
            if candidate
            else None
        )
        if decision is None and not b:
            return
        new = (F, b) if decision is None else decision
        G, t = new
        v = G[:, t]
        old = F[:, b] if b else np.zeros_like(v)
        f = v - old
        assert f.min() > -1.0e-8 and (f - F[:, 0]).max() < 1.0e-8
        info = dict(added=decision is not None, m=F.shape[1] - 1, b=b or 0, weights=False)
        res = project(g, np.column_stack([1.0 - v, v]), beam, times)
        if res is None:
            if decision is None:
                return
            return info, np.column_stack([f, np.ones((len(f), 3))])
        q, y = res
        info.update(q)
        info["weights"] = True
        return info, np.column_stack([f, y])
