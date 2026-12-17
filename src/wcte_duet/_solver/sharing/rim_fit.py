"""Repartition joined optical sources at physically distinct fitted turns.
No event history is used. Keep the unconstrained incident charge estimate available.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..fit_scope import replace_attribute
from ..ring_geometry import assess


def rim(X, U, V, pre, post):
    vertex = np.asarray(X, dtype=float) / 10.0 - np.array([0.0, 42.476249695, 0.0])
    try:
        z = assess(vertex, U, V, float(np.degrees(pre)), float(np.degrees(post)), disks=False)
    except ValueError as ex:
        if "Outside" in str(ex):
            return None
        raise
    return dict(
        z,
        vertex_cm=vertex.tolist(),
        incoming=np.asarray(U).tolist(),
        outgoing=np.asarray(V).tolist(),
        theta_in_deg=float(np.degrees(pre)),
        theta_out_deg=float(np.degrees(post)),
    )


def reopen(st, fit, tag, details, *, half_spacing=False):
    from ..optics.model.bridge_soft_mesh.source import trajectory
    from ..optics.model.bridge_soft_mesh.material import material
    from ..views.scatter_view import paths_for
    from ..light.wall_entrance_sections import redistribute
    from ..optics.reviews.prompt_ownership import ownership, source_columns
    from wcte_duet.support import apply
    from ..optics.reviews.photon_partition import photon_numbers
    from ..optics.reviews.expected_dice import partition

    r = st["rows"][st["j"]]
    ch = st.get("ch")
    t = r.get("_template")
    if t is None or ch is None or "_rates" not in r:
        return
    groups = r.get("_kept", t.core_groups)
    at = st["at"]
    if not any(len(g) > 1 for g in groups):
        return
    f = fit["fractions"]
    q = fit["charges"]
    w = np.minimum(q, 2.0)
    old = r["fractions"]["prompt"][at, 1:]
    if len(groups) != old.shape[1] or not f.shape[1] > 1 or not len(q):
        return
    R = r["_rates"]
    T = t.center + np.asarray(r["clocks"])[t.time_groups]
    paths = paths_for(r)
    offset = r.get("_wall_return_start", R.shape[1])
    s = ch.selection
    ix = ch.model.ix

    def track(c):
        if c not in paths or c >= R.shape[1] or c < 1:
            return
        sp, x = paths[c]
        x = np.asarray(x)
        if sp not in ("pion", "proton") or x.shape != (12,) or x[9] * x[10] <= 0:
            return
        m = material(sp)
        d = x[9] * 1000.0
        if d < m["margin_mm"]:
            return
        P, U = trajectory(x, np.array([0.0, 1.0]))[:2]

        def opening(z):
            en = float(m["energy_at"](max(z, 0.0)))
            s2 = 1.0 - (m["mass"] / (en + m["mass"])) ** 2
            cosine = 1 / (1.344 * np.sqrt(max(1.0e-14, s2)))
            return np.arccos(cosine) if cosine < 1.0 else None

        return (P, U, opening(d), opening(d * (1 - x[10])))

    choices = []
    for idx, gr in enumerate(groups):
        if len(gr) < 2:
            continue
        g = sorted(int(c) for c in gr if c < offset)
        wall = sorted(int(c) for c in gr if c >= offset)
        if len(g) < 2:
            continue
        d = [track(c) for c in g]
        if any(t is None for t in d):
            continue
        ov = w @ np.minimum(old[:, idx, None], f[:, 1:])
        col = int(np.argmax(ov)) + 1
        if ov[col - 1] <= 0.5 * max(w @ old[:, idx], w @ f[:, col]):
            continue
        for i in range(1, len(g)):
            A, U, _, pre = d[i - 1]
            B, V, post, _ = d[i]
            if pre is None or post is None or np.linalg.norm(A[-1] - B[0]) > 0.1:
                continue
            z = rim(A[-1], U[-1], V[0], pre, post)
            if not z:
                continue
            note = dict(**z, column=col, beam=col == tag, eligible=False)
            details.append(note)
            if half_spacing:
                if col != tag or z["score"] < 0.5:
                    continue
            elif not z["one_pitch"]:
                continue
            args = redistribute(r, g, g[:i], g[i:], wall, R, T)
            if args is None:
                continue
            rate, mu, parts = args
            if len(s.time) != len(r["fractions"]["prompt"]) or len(ix) != len(s.time):
                continue
            F, P = ownership(
                s.time,
                s.gate,
                rate[ix],
                mu[ix],
                s.width[ix],
                s.obs.offsets,
                s.obs.coefficients,
                source_columns(parts),
            )
            expected = P[at].sum(0)
            note["expected"] = expected.tolist()
            if np.min(expected) < minimum_pmts():
                continue
            share = np.column_stack([F[at][:, l].sum(1) for l in parts])
            if not np.isfinite(share).all() or share.min() < -1.0e-10:
                continue
            den = share.sum(1)
            if np.any((den <= 1.0e-25) & (f[:, col] > 1.0e-10)):
                continue
            ratio = np.divide(share[:, 0], den, out=np.zeros_like(den), where=den > 1.0e-25)
            base = f[:, col]
            prior = np.column_stack((1 - base, base * ratio, base * (1 - ratio)))
            y = partition(prior, photon_numbers(q), w, fit["pmt_ids"])
            if y.shape != prior.shape:
                continue
            scale = y[:, 1:].sum(1)
            p = np.divide(y[:, 1], scale, out=ratio.copy(), where=scale > 1.0e-12)
            p = np.clip(p, 0.0, 1.0)
            out = np.column_stack((f[:, :col], base * p, base * (1 - p), f[:, col + 1 :]))
            if apply(out, fit["pmt_ids"])[1]["removed"]:
                continue
            note["eligible"] = True
            choices.append((float(min(expected)), col, out, note))
    if choices:
        _, col, out, note = max(choices, key=lambda x: x[0])
        note["used"] = True
        return out, col


def fit_hits(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    pmt_id_space="wcte",
    event_id=0,
    prompt_window_ns=None,
):

    from . import visible_choice
    from ..beam import primary_fit
    from ..views import optical_view
    from ..views.scatter_view import topology

    prepare = visible_choice.prepare
    st = {}

    def capture(note, registered, store, detail, before):
        prepare(note, registered, store, detail, before)
        if "_choices" in note:
            rows, rep, j, at = note["_choices"]
            st.update(rows=rows, j=j, at=at, ch=store.get("ch"))

    with replace_attribute(visible_choice, "prepare", capture):
        fit, detail, meta = primary_fit.fit_hits(
            pmt_ids,
            charges_pe,
            times_ns,
            incoming_particle=incoming_particle,
            pmt_id_space=pmt_id_space,
            event_id=event_id,
            prompt_window_ns=prompt_window_ns,
        )
    tag = detail["primary"]["beam_column"]
    F = fit["fractions"]
    info = {}
    top = {}
    joins = []
    opened = None
    if st and tag and incoming_particle != "muon":
        with replace_attribute(optical_view, "junction", rim):
            info = optical_view.read_state(st["rows"], st["j"], st["at"], fit)
        top = topology(st["rows"][st["j"]], st["at"], fit)
        opened = reopen(st, fit, tag, joins)
    obs = dict(
        state=bool(st),
        beam_before=tag,
        physical=top.get("beam"),
        entry=top.get("entry"),
        labels=top.get("assigned") or info.get("labels", []),
        edges=info.get("edges", []),
        joined=joins,
    )

    col = None
    if opened is not None:
        F, col = opened
        obs["split"] = col
        obs["beam_before"] = tag + int(col < tag)
        lab = list(obs["labels"])
        if lab:
            lab[col - 1 : col] = ["h", "h"]
            obs["labels"] = lab
        for e in obs["edges"]:
            if e["left"] >= col:
                e["left"] += 1
            if e["right"] > col:
                e["right"] += 1
    A, b = optical_view.view(F, obs, metric="score", minimum=1.0, omit=True)
    assert np.allclose(A.sum(1), 1.0, atol=1.0e-9, rtol=0) and np.isfinite(A).all()
    obs["beam_column"] = b
    out = dict(
        fit, fractions=A, hard_labels=A.argmax(1), shared_charge_pe=fit["charges"][:, None] * A
    )
    return out, dict(detail, rims=obs, split_arrays=[F] if col else []), meta, fit
