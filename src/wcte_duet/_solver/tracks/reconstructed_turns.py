"""Measured first-junction candidates from the C/D grouping record.
No event labels, energy metadata or photon associations enter this function.
"""

import numpy as np


def candidates(grouping, count):
    """Return directed edges from the tagged column to distinct reported columns.
    Ordering uses distance to the surveyed entry port, then decreasing separation.
    Missing edges are a missing angular measurement, never a zero-angle turn.
    """
    if not grouping or not grouping.get("beam_column") or count < 2:
        return []
    v = grouping
    lab = v["labels"]
    b = v["beam_before"]
    if not lab:
        return []
    g = list(range(len(lab) + 1))
    for j, c in enumerate(lab, 1):
        if c == "e" and j != b:
            g[j] = 0
    for z in v["edges"]:
        if z["score"] >= 1.0:
            continue
        l, r = g[z["left"]], g[z["right"]]
        if l and r:
            g = [l if a == r else a for a in g]
    columns = list(dict.fromkeys(g))
    final = [columns.index(a) for a in g]
    assert len(columns) == 1 + count and final[b] == v["beam_column"]
    out = []

    def add(z, left, right, kind):
        j, k = final[left], final[right]
        if j != final[b] or not k or j == k or z["score"] < 1.0:
            return
        d = float(np.linalg.norm(np.asarray(z["vertex_cm"]) - [0.0, -42.476249695, -134.8763]))
        out.append(dict(z, left=j, right=k, kind=kind, port_cm=d))

    for z in v["edges"]:
        add(z, z["left"], z["right"], "edge")
    for z in v["joined"]:
        if z.get("used"):
            assert z["column"] == v.get("split")
            add(z, z["column"], z["column"] + 1, "reopened")
    return sorted(out, key=lambda u: (u["port_cm"], -u["score"], u["right"]))
