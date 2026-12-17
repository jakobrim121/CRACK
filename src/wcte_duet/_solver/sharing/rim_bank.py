"""Project fitted physical path identities through a bank of competing optical descriptions.
All quantities here come from the digit fit or survey. Retain an unmodified incident partition.
"""

import numpy as np
from ..fit_scope import replace_attribute


def fields(r, at):
    from ..views.scatter_view import paths_for

    if "_template" not in r or "_rates" not in r:
        return
    g = r.get("_kept", r["_template"].core_groups)
    f = r["fractions"]["prompt"][at, 1:]
    if f.shape[1] != len(g) or not len(g):
        return
    paths = paths_for(r)
    charged = {int(j) for j, (sp, _) in paths.items() if sp in ("proton", "pion")}
    shower = {int(j) for j, (sp, _) in paths.items() if sp == "electron"}
    for group, _ in [*r.get("_electron_paths", []), *r.get("_shower_sites", [])]:
        shower.update(map(int, group))
    H = [j for j, cols in enumerate(g) if set(cols) & charged]
    E = [j for j, cols in enumerate(g) if j not in H and set(cols) & shower]
    if not (H or E):
        return
    return np.column_stack((f[:, H].sum(1), f[:, E].sum(1)))


def consensus(state, raw):
    F = raw["fractions"][:, 1:]
    q = np.minimum(2.0, raw["charges"])
    n = F.shape[1]
    if not n or not state:
        return [], [], 0
    y = F.T @ q
    votes = []
    score = []
    seen = set()
    for r, rep in zip(state["rows"], state["reps"]):
        key = id(r)
        if key in seen or not np.isfinite(rep["score"]):
            continue
        seen.add(key)
        M = fields(r, state["at"])
        if M is None or not np.isfinite(M).all():
            continue
        # Distinguish groups by how much measured charge co-occurs with each
        # physical light field, preserving fractional probabilities at overlap.
        s = (F.T * q) @ M / np.maximum(y[:, None], 1.0e-12)
        score.append(float(rep["score"]))
        votes.append(s)
    if not score:
        return ["?"] * n, [], 0
    score = np.asarray(score)
    s = np.stack(votes)
    mass = np.exp(0.5 * (score - score.max()))
    best = np.einsum("i,ijk->jk", mass / mass.sum(), s)
    # For unknown optical columns, compare the two most likely physical
    # alternatives over all models that actually claim a majority of the group.
    order = np.argsort(-score)
    elig = s.sum(2) > 0.5
    idx = np.argmax(elig[order], axis=0)
    j = order[idx]
    resolved = s[j, np.arange(n)]
    resolved[~elig.any(0)] = 0.0
    labels = []
    info = []
    for i, (h, e) in enumerate(best):
        ch, ce = resolved[i]
        label = "e" if e > 0.5 else "h" if h > 0.5 else "?"
        if label == "?" and max(ch, ce) > 0.5:
            label = "e" if ce > ch else "h"
        labels.append(label)
        info.append([round(float(z), 5) for z in (h, e, ch, ce, score.max() - score[j[i]])])
    return labels, info, len(score)


def fit_hits(*args, **kw):

    from .rim_logic import fit_hits as fit
    from ..views.optical_view import view
    from . import visible_choice

    prepare = visible_choice.prepare
    st = {}

    def remember(note, *a):
        prepare(note, *a)
        if "_choices" in note:
            rows, reps, j, at = note["_choices"]
            st.update(rows=rows, reps=reps, j=j, at=at)

    with replace_attribute(visible_choice, "prepare", remember):
        prev, detail, meta, raw = fit(*args, **kw)
    obs = detail["rims"]
    tag = detail["primary"]["beam_column"]
    if kw["incoming_particle"] == "muon" or not st or not tag:
        return prev, detail, meta, raw
    F = raw["fractions"]
    estimated, info, n = consensus(st, raw)
    split = obs.get("split")
    if split:
        F = detail["split_arrays"][0]
        if estimated:
            estimated[split - 1 : split] = ["h", "h"]
    labels = obs["labels"] or ["?"] * (F.shape[1] - 1)
    revised = [
        core if core != "?" else estimated[i] if estimated else "?" for i, core in enumerate(labels)
    ]
    obs["marker"] = dict(estimated=estimated, prior=labels, votes=info, n=n)
    obs["labels"] = revised
    A, b = view(F, obs, metric="score", minimum=1.0, omit=True)
    obs["beam_column"] = b
    out = dict(
        raw, fractions=A, hard_labels=A.argmax(1), shared_charge_pe=raw["charges"][:, None] * A
    )
    return out, detail, meta, raw
