"""Apply the same measured changes to the hadron-focused output.
A group must be present with identical membership before any transfer.
Do not infer a new vertex from the number of groups.
"""

import numpy as np


def project(E, e, F, f, mode, j=0, split=None):
    if not mode or not e or not f or not np.array_equal(E[:, e], F[:, f]):
        return E, e, False
    if mode == "split":
        if split is None or not np.allclose(split.sum(1), E[:, e], atol=1.0e-10, rtol=0):
            return E, e, False
        G = np.column_stack((E, split[:, 1]))
        G[:, e] = split[:, 0]
        return G, e, True
    matches = [i for i in range(1, E.shape[1]) if i != e and np.array_equal(E[:, i], F[:, j])]
    if len(matches) != 1:
        return E, e, False
    c = matches[0]
    if mode == "tag":
        return E, c, True
    if mode == "merge":
        G = np.delete(E, c, axis=1)
        k = e - int(c < e)
        G[:, k] += E[:, c]
        return G, k, True
    raise ValueError("Unknown projection")


def readout(W):
    from ..views.incident_view import estimate_column

    Q = W["geometry_q"]
    E = Q["hadronic"]
    e = E["beam_column"]
    F0 = E["groups"]
    v = F0["fractions"]
    M = Q["mixed"]
    F = M["groups"]["fractions"]
    f = M["beam_column"]
    modes = [bool(W["split"]), W["merged"], bool(Q["pooled"]), Q["retagged"]]
    mode = None
    j = 0
    parts = None
    if sum(modes) == 1:
        if W["split"]:
            mode = "split"
            parts = W["groups"]["fractions"][:, [W["beam_column"], -1]]
        elif W["merged"]:
            mode = "merge"
            j = W["review"]["col"]
        elif Q["retagged"]:
            mode = "tag"
            j = Q["beam_column"]
        elif len(Q["pooled"]) == 1:
            mode = "merge"
            j = Q["pooled"][0]
    G, k, active = project(v, e, F, f, mode, j, parts)
    h = (
        dict(F0, fractions=G, hard_labels=G.argmax(1), shared_charge_pe=F0["charges"][:, None] * G)
        if active
        else F0
    )
    return dict(
        groups=h,
        count=G.shape[1] - 1,
        beam_column=k,
        incident=estimate_column(h, k) if active else E["incident"],
        applied=mode if active else None,
    )
