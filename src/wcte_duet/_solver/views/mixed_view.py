"""Inclusive optical readout F. Preserve possible lepton columns and a separate hadronic view."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def inclusive(ids, raw, tag, info, timed=None):
    n = raw.shape[1] - 1
    split = info.get("split")

    # Mapping from the optional late split back to simultaneous fit columns.
    def origin(j):
        return j - int(bool(split and j > split))

    labels = list(info["labels"]) or ["?"] * (n + int(bool(split)))
    if split:
        labels.pop(split)
    assert len(labels) == n
    dest = list(range(n + 1))

    def pair(z):
        return origin(z["left"]), origin(z["right"])

    for z in info["edges"]:
        if z["score"] >= 1.0:
            continue
        j, k = pair(z)
        if "e" in (labels[j - 1], labels[k - 1]):
            continue
        a, b = dest[j], dest[k]
        dest = [a if d == b else d for d in dest]
    uniq = list(dict.fromkeys(dest))
    remap = [uniq.index(x) for x in dest]
    G = (
        raw.copy()
        if len(uniq) == len(dest)
        else np.column_stack([raw[:, np.array(dest) == j].sum(1) for j in uniq])
    )
    b = remap[tag] if tag else None
    fit = False
    if timed is not None and b and np.allclose(G[:, b], raw[:, tag], atol=1.0e-10, rtol=0):
        residual = G[:, 0] + G[:, b] - timed
        if (
            np.min(residual, initial=0.0) >= -1.0e-10
            and len(np.unique(ids[timed > 1.0e-10])) >= minimum_pmts()
        ):
            G[:, b] = timed
            G[:, 0] = np.maximum(0.0, residual)
            fit = True
    turns = []
    for z in info["edges"]:
        j, k = pair(z)
        if (
            z["score"] < 1.0
            or remap[j] != b
            or b == remap[k]
            or "e" in (labels[j - 1], labels[k - 1])
        ):
            continue
        d = float(np.linalg.norm(np.asarray(z["vertex_cm"]) - [0.0, -42.476249695, -134.8763]))
        turns.append(dict(z, left=b, right=remap[k], kind="edge", port_cm=d))
    turns.sort(key=lambda z: (z["port_cm"], -z["score"], z["right"]))
    assert np.allclose(G.sum(1), 1.0, atol=1.0e-9, rtol=0) and G.min(initial=0.0) >= -1.0e-10
    return dict(
        fractions=G,
        count=G.shape[1] - 1,
        beam_column=b,
        turns=turns,
        timed=fit,
        restored=bool(split),
        removed=[],
        optical_labels=[labels[j - 1] if dest.count(j) == 1 else "h" for j in uniq[1:]],
    )


def finish(grouped, detail, raw, times_ns, incoming_particle):
    from .continuous_view import finish as hadronic

    # Return both views. Keep the hadronic projection and original incident estimate intact.
    pure = hadronic(grouped, detail, raw, times_ns, incoming_particle)
    if incoming_particle == "muon":
        return dict(pure, hadronic=pure, optical_labels=[])
    from .incident_view import estimate_column

    ids = raw["pmt_ids"]
    q = raw["charges"]
    B = raw["fractions"]
    tag = detail["primary"]["beam_column"]
    from ..beam.incident_products import estimates

    aux = estimates(ids, q, np.asarray(times_ns)[raw["input_indices"]], B, tag, incoming_particle)
    timed, endpoints = aux if aux else (None, None)
    g = inclusive(ids, B, tag, detail["rims"], timed)
    A = g.pop("fractions")
    groups = dict(raw, fractions=A, hard_labels=A.argmax(1), shared_charge_pe=q[:, None] * A)
    return dict(
        g,
        groups=groups,
        incident=estimate_column(groups, g["beam_column"]),
        hadronic=pure,
        endpoint_estimates=endpoints,
    )
