"""Joint beam / daughter / kink reconstruction with alternative masses.

Use the current measured turn only as a seed. Fit the nuisance length, energy
and identity of the secondary before asking for a second elastic deflection.
The primary axis is tied to the port but the fitted exit direction is free.
No event energies, process labels or identities enter the likelihood.
"""

import numpy as np
from ..tracks.linked_bend import Light, M, PORT, kinetic, solutions, unit
from ..tracks.path_duel import GAIN, basis, water
from ..vertices.shared_vertex import prongs
from ..tracks.channel_track import ceiling, P
from .follow_arm import grid as coarse, basis as oriented
from ..tracks.path_duel import radiant, tables, theta, extent
from ..ring_geometry import towall_cm
from functools import lru_cache


@lru_cache(2)
def margin(m):
    return radiant(tables(m)[1][0] + 30.0, m)


def models(beam, h, sp, g, y, X, p, n, raw):
    mi = M[beam]
    mo = M[sp]
    u = h["u"]
    z = h["z"]
    L = h["L"]
    axis = unit(np.cross(u, z))
    a, b = h["op_in"], h["op_out"]

    sa = margin(mi)
    sb = margin(mo)

    def energy(R0):
        return ceiling(kinetic(R0, mi), u @ z, mi, mo, 16.0 * P)

    options = []
    # A modest opening change allows large range differences near saturation.
    # Seed from the fitted cone and a second, faster daughter.
    frame = oriented(h["vertex"], z)
    rows = coarse(g, h["j"], frame, b, sp) + coarse(g, h["j"], frame, b + 0.075, sp)
    depths = set()
    for cost, l, rg, match, kind in sorted(rows, key=lambda r: r[0]):
        if match < 0.30 or (l, rg) in depths:
            continue
        depths.add((l, rg))
        options.append((l, rg + sb, match))
        if len(options) >= 4:
            break
    if not options:
        return
    cache = {}

    def trial(L1, rin, rout, s):
        if rin < sa or rout <= sb or L1 < 2.0 or L1 > towall_cm(PORT, u)[0] - 0.25:
            return
        E = energy(rin)
        if E < kinetic(sb, mo):
            return
        rout = min(rout, radiant(E, mo))
        s = min(s, towall_cm(PORT + L1 * u, z)[0], rout - sb)
        if s < 4.0:
            return
        key = tuple(round(t, 4) for t in [L1, rin, rout, s])
        if key in cache:
            return cache[key]
        oh = theta(mi, kinetic(rin, mi))
        ok = theta(mo, kinetic(rout, mo))
        c = dict(L=L1, s=s, rem=rin, daughter=rout, mi=mi, mo=mo, u=u, z=z, cross=axis)
        f = Light(c, y, X, p, n)
        q = f.optimize(f.scale)
        penalty = (
            0.5 * ((L1 - L) / 7.9883) ** 2
            + 0.5 * ((a - oh) / 0.04) ** 2
            + 0.5 * ((b - ok) / 0.065) ** 2
        )
        score = q["score"] - penalty
        cache[key] = (score, c, q)
        return cache[key]

    rin = max(h["rem"], sa)
    if energy(rin) < kinetic(sb + 4.0, mo):
        rin = max(rin, extent(a + 0.04, mi))
        if energy(rin) < kinetic(sb + 4.0, mo):
            return
    for l, r, match in options:
        trial(L, rin, r, l)
    l0, r0, qual = options[0]
    for da in (-0.035, 0.035):
        r = max(sa, extent(a + da, mi))
        trial(L, r, r0, l0)
    # Permit a longer daughter than the coarse seed, particularly where the
    # optical thickness has been underestimated by the first fit.
    if not cache:
        return
    for dh in (1.0, 0.5):
        score, c, q = max(cache.values(), key=lambda row: row[0])
        L1, ri, ro, l = [c[m] for m in ["L", "rem", "daughter", "s"]]
        da = min(7.9883, 0.3 * min(L1, l)) * dh
        ds = min(19.0, max(5.0, 0.35 * l)) * dh
        phi = theta(mo, kinetic(ro, mo))
        for sign in (-1.0, 1.0):
            dx = sign * da
            trial(L1 + dx, ri - dx, ro - dx, l - dx)
            trial(L1, ri, ro, l + sign * ds)
            rt = extent(phi + sign * dh * 0.035, mo)
            trial(L1, ri, rt, l)
            if sign > 0:
                trial(L1, ri, max(rt, ro + ds), l + ds)
        if dh == 1.0:
            # A range-limited daughter and a track with the highest allowed
            # speed supply two additional endpoints at the measured direction.
            trial(L1, ri, ro, ro - sb)
            trial(L1, ri, radiant(energy(ri), mo), l)
    score, c, q = max(cache.values(), key=lambda row: row[0])
    f = Light(c, y, X, p, n)
    valid = f.proposals(q)
    rin = c["rem"]
    rout = c["daughter"]
    L1 = c["L"]
    s = c["s"]
    base = dict(
        sp=sp,
        score=score,
        raw=q["score"],
        L=L1,
        l=s,
        shift=L1 - h["L"],
        start=l0,
        rg=rout - sb,
        ki=kinetic(rin, mi),
        ko=kinetic(rout, mo),
        limit=float(energy(rin)),
        n=len(cache),
        quality=qual,
        amp=q["w"][-3],
        initial=np.degrees(theta(mi, kinetic(rin, mi))),
        final=np.degrees(theta(mo, kinetic(rout, mo))),
    )
    assert base["ko"] <= base["limit"] + 0.01
    return base, f, q, valid


def estimate(h, g, beam):
    p, n, rev, *_ = water(beam)
    ids = g["pmt_ids"]
    q = g["charges"] / GAIN
    G = g["fractions"]
    if np.linalg.norm(np.cross(h["u"], h["z"])) < 1.0e-6:
        return
    y = np.bincount(rev[ids], weights=q * (G[:, h["b"]] + G[:, h["j"]]), minlength=len(p))
    if y.sum() < 30.0:
        return
    raw = np.bincount(rev[ids], weights=q, minlength=len(p))
    X = basis(beam, y)
    fits = [models(beam, h, sp, g, y, X, p, n, raw) for sp in M]
    keep = sorted([t for t in fits if t is not None], key=lambda t: -t[0]["score"])
    if not keep:
        return
    rec, f, base, opts = keep[0]
    note = {a: h[a] for a in ["b", "j", "tag", "source"]}
    note["angle"] = np.degrees(np.arccos(np.clip(h["u"] @ h["z"], -1.0, 1.0)))
    note.update(rec)
    if len(keep) > 1:
        loser = keep[1][0]
        note.update(
            advantage=rec["score"] - loser["score"],
            alt_l=loser["l"],
            alt_quality=loser["quality"],
            alt_ko=loser["ko"],
        )
    primary = f.bin(base["mu"] * f.first[f.i])
    sec = f.bin(base["mu"] * ~f.first[f.i])
    pair = G[:, h["b"]] + G[:, h["j"]]
    w = np.minimum(2.0, g["charges"])
    left = np.divide(primary, primary + sec, out=np.zeros_like(y), where=primary + sec > 1.0e-10)[
        rev[ids]
    ]

    def dice(x, t):
        return 2.0 * (w @ np.minimum(x, t)) / max(0.001, w @ (x + t))

    note.update(
        share0=dice(left * pair, G[:, h["b"]]),
        share1=dice((1.0 - left) * pair, G[:, h["j"]]),
        support=w @ (pair * ((primary + sec) / base["v"])[rev[ids]]) / max(0.001, w @ pair),
    )
    a = np.zeros((len(ids), 8))
    for index, key in enumerate(["early", "late"]):
        sol = solutions(f, base, opts, index == 0, raw, rev, ids)
        if sol is None:
            continue
        note[key], a[:, 4 * index : 4 * (index + 1)] = sol
    if "early" in note or "late" in note:
        return note, a


def measure(Z, beam, times):
    h = prongs(Z, beam)
    if h is not None:
        return estimate(h, Z["groups"], beam)
