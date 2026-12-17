"""Small-circle consensus for a short first daughter in unassigned light.
Three distinct modules define a circle. Score all modules and condition on
the available field. No incoming or other assigned fraction can be moved.
Units cm, MeV, ns, radians and PE.
"""

from wcte_duet.settings import minimum_pmts
import itertools
from functools import lru_cache
import numpy as np
from ..tracks.parallax_track import (
    photon,
    shower,
    chart,
    module,
    contrast,
    SAT as SAT,
    rays,
    incoming,
)
from ..tracks.channel_track import (
    M,
    P,
    ceiling,
    theta,
    lookup,
    strength,
    water,
    GAIN,
    PORT,
    N,
    H,
    neighbors,
    unit,
    DSP,
)
from ..ring_geometry import assess
from ..tracks.path_duel import radiant
from ..tracks.tail_edge import edge, eligible
from ..beam.mass_bend import margin

PITCH = 7.9883


@lru_cache(52)
def triples(n):
    return np.array(list(itertools.combinations(range(n), 3)), int).T


def seeds(V, mod, weights, limit=56):
    # Ordered thinning among adjacent tubes in a module, then triangle
    # voting in direction and radius. Normals are oriented toward the hits.
    ix = np.flatnonzero(weights > 1.0e-5)
    if len(ix) < 9:
        return []
    rank = ix[np.argsort(-weights[ix], kind="stable")]
    s = np.array([0] * len(weights), int)
    for i in np.unique(mod[rank]):
        js = rank[mod[rank] == i]
        s[js] = np.arange(len(js))
    priority = weights / (1.0 + s / 2.0)
    rank = rank[np.argsort(-priority[rank], kind="stable")[:limit]]
    a, b, c = rank[triples(len(rank))]
    take = (mod[a] != mod[b]) & (mod[b] != mod[c]) & (mod[a] != mod[c])
    if not take.any():
        return []
    a, b, c = a[take], b[take], c[take]
    raw = np.cross(V[b] - V[a], V[c] - V[a])
    size = np.linalg.norm(raw, axis=1)
    u = raw / np.maximum(size[:, None], 1.0e-10)
    z = (u * V[a]).sum(1)
    quality = size / np.maximum(0.001, 1.0 - z * z)
    take = (abs(z) < np.cos(0.105)) & (abs(z) > np.cos(0.79)) & (quality > 1.0)
    if not take.any():
        return []
    u = u[take] * np.sign(z[take, None])
    ang = np.arccos(abs(z[take]))
    w = np.cbrt(weights[a[take]] * weights[b[take]] * weights[c[take]]) * quality[take]
    # Stagger two grids so an axis on a bin edge can be recovered.
    X = np.column_stack((u, ang))
    vectors = []
    for phase in (0.0, 0.5):
        label = np.floor((X + 1.0) / 0.085 + phase).astype(int) @ np.array([1, 32, 1024, 32768])
        a, t = np.unique(label, return_inverse=True)
        t = t.ravel()
        val = np.bincount(t, weights=w)
        v = np.argsort(-val)[:48]
        vectors.append(np.column_stack([np.bincount(t, weights=w * x)[v] / val[v] for x in X.T]))
    Z = np.vstack(vectors)
    U = unit(Z[:, :3])
    a = Z[:, 3]
    R = V[ix]
    v = weights[ix]
    # Iteratively trim in the angular coordinate and re-estimate plane
    # normal. Weighted angular completeness penalizes a single bright blob.
    for scale in (0.068, 0.045, 0.034):
        d = R @ U.T
        res = np.arccos(np.clip(d, -1.0, 1.0)) - a
        f = np.exp(-0.5 * (res / scale) ** 2) * v[:, None]
        obs = f.sum(0)
        t = f / np.maximum(obs, 1.0e-10)
        center = t.T @ R
        tensor = (t.T @ (R[:, :, None] * R[:, None, :]).reshape(len(R), 9)).reshape(-1, 3, 3)
        cov = tensor - center[:, :, None] * center[:, None, :]
        e, u = np.linalg.eigh(cov)
        z = u[:, :, 0]
        z[(z * U).sum(1) < 0.0] *= -1.0
        U = unit(0.2 * U + 0.8 * z)
        a = np.arccos(np.clip((center * U).sum(1), -1.0, 1.0))
    value = obs * np.sqrt(np.clip(2.0 * e[:, 1] / np.maximum(0.01, np.sin(a) ** 2), 0.0, 1.0))
    pool = []
    for j in np.argsort(-value):
        if a[j] < 0.1 or a[j] > 0.785 or value[j] < 1.0:
            continue
        if any(u @ U[j] > 0.997 and abs(op - a[j]) < 0.08 for _, u, op in pool):
            continue
        pool.append((value[j], U[j], a[j]))
        if len(pool) >= 6:
            break
    return pool


def direct(R, dirs, rads, beam, ki, axis, y, B, edge=edge):
    # Translate the fitted mean angular radius to the opening at the
    # origin, profiling the initial kinetic energy and radiation length.
    champion = None
    for sp in (beam, "pion" if beam == "proton" else "proton"):
        mass = M[sp]
        low = lookup(mass)[1][0] + 30.0
        minimum = theta(mass, low)

        def scan(u, op, distance):
            nonlocal best
            maxe = ceiling(ki, u @ axis, M[beam], mass, 16.0 * P)
            upper = theta(mass, np.maximum(maxe, low))
            op = np.clip(op, minimum, upper)
            S, _, _, L, _, _ = edge(R, u, op, distance, sp)
            score, amp = strength(S, y, B, 0.8, 1.2)
            score[maxe < low] = -1.0e9
            j = score.argmax()
            if score[j] > 0.0 and (best is None or score[j] > best[0]):
                best = score[j], u[j], op[j], L[j], amp[j] * S[j], sp, amp[j], maxe[j]

        best = None
        u = np.repeat(dirs, 6, axis=0)
        r = np.repeat(rads, 6)
        L = np.tile(np.array([4.0, 9.0, 18.0, 32.0, 18.0, 1.0e4]), len(dirs))
        a = r + np.tile([0.012, 0.025, 0.05, 0.085, 0.13, 0.105], len(dirs))
        scan(u, a, L)
        if not best:
            continue
        J = np.vstack((np.eye(4), -np.eye(4)))
        for step in (0.055, 0.030, 0.018, 0.010, 0.006, 0.003):
            _, u, op, L, *_ = best
            scan(
                unit(u + step * J[:, :2] @ chart(u)),
                op + step * J[:, 2],
                np.maximum(
                    1.0, L + step * (J[:, 3] * max(65.0, 4.0 * L) + J[:, 2] * min(120.0, 4.0 * L))
                ),
            )
        if champion is None or champion[0] < best[0]:
            champion = best
    return champion


def search(R, x, beam, axis, ki, y, B, seed, *, use_margin=True):
    if use_margin:
        from ..tracks.tail_edge import edge
    else:
        from ..tracks.parallax_track import edge
    mod = module(beam)
    pool = seeds(R[1], mod, seed)
    if not pool:
        return
    dirs = np.stack([u for _, u, a in pool])
    rads = np.array([a for _, u, a in pool])
    candidate = direct(R, dirs, rads, beam, ki, axis, y, B, edge=edge)
    if not candidate:
        return
    val, u, op, L, S, sp, amp, lim = candidate
    ix = np.argmax(dirs @ u)

    k = M[sp] * (1.0 / np.sqrt(max(1.0e-9, 1.0 - (1.0 / (1.344 * np.cos(op))) ** 2)) - 1.0)
    if use_margin:
        visible = min(L, eligible(op, sp))
    else:
        total = radiant(k, M[sp])
        visible = min(L, max(0.0, total - margin(M[sp])))
    if visible <= 0.1:
        return
    A, g, s, _, _, blur = edge(R, u, op, L, sp)
    assert np.allclose(A[0] * amp, S)
    # The last 30 MeV of radiation still enters the exposure calculation.
    C = np.minimum(edge(R, u, op, visible, sp)[0][0] * amp, S)
    ix0 = S / (B + S)
    off = C / (B + S)
    taken = y * off
    if np.minimum(1.0, taken).sum() < 8:
        return

    def compare(null):
        return (y * np.log((B + S) / (B + null)) + null - S) / DSP

    def scores(null, k):
        t = compare(null)
        a, b, c = contrast(t, y, mod)
        return {k: a, k + "_held": b, k + "_pull": c}

    cloud = blur(0.10)[0]
    cloud *= S.sum() / max(0.001, cloud.sum())

    # Profile lower-energy endpoints, the continuation of the incoming
    # track and both sharp and extended conversion alternatives.
    def best(A):
        ll, r = strength(A, y, B, 0.4, 1.6)
        j = np.argmax(ll)
        return r[j] * A[j]

    quiet = []
    V = np.vstack((u, dirs[ix], axis))
    for name in ("pion", "proton"):
        energy = lookup(M[name])[1][0] + np.array([15.0, 30.0])
        a = theta(M[name], energy)
        T = edge(R, np.repeat(V, 2, axis=0), np.tile(a, len(V)), 1.0e4, name)[0]
        quiet.extend(T)
    tail = best(np.asarray(quiet))
    op0 = float(theta(M[beam], ki))
    if op0 <= 0.0:
        return
    T = edge(R, axis, op0, np.array([4.0, 10.0, 25.0, 80.0, 1.0e4]), beam)[0]
    continuation = best(T)
    mask = seed * ix0
    if mask.sum() < 4.0:
        return
    U = np.vstack([u, dirs[:3]])
    e = photon(R, U, mask, y, B)
    v = shower(R, U, x, y, B)
    E = e[-1] if e else np.zeros_like(y)
    A = v[-1] if v else np.zeros_like(y)
    # A conditional score on the footprint itself. Distinct tubes
    # spanning the cone, including its less illuminated side.
    V = R[1] @ chart(u).T
    phi = np.arctan2(V[:, 1], V[:, 0])

    def harmonic(mass):
        p = mass / max(0.01, mass.sum())
        return np.array(
            [p @ np.cos(phi), p @ np.sin(phi), p @ np.cos(2.0 * phi), p @ np.sin(2.0 * phi)]
        )

    diff = harmonic(taken) - harmonic(C)
    cells = np.bincount(mod, weights=np.minimum(1.0, taken))
    sectors = np.bincount(
        np.floor((phi + np.pi) * 4 / np.pi).astype(int) % 8,
        weights=np.minimum(1.0, taken),
        minlength=8,
    )
    info = assess(x + PORT, axis, u, np.degrees(op0), np.degrees(op), disks=False, pitch_cm=PITCH)
    f = dict(
        sp=sp,
        ki=ki,
        ko=k,
        maxe=lim,
        op=np.degrees(op),
        length=L,
        visible=visible,
        amp=amp,
        angle=info["angle_deg"],
        pitch=info["score"],
        wall=info["L_out_cm"],
        axis=u.tolist(),
        index=int(ix),
        seed=pool[ix][0],
        sites=np.minimum(1.0, taken).sum(),
        charge=taken.sum(),
        light=C.sum(),
        kept=C.sum() / max(0.001, S.sum()),
        tail_pe=tail.sum(),
        em_pe=E.sum(),
        gamma_pe=A.sum(),
        ambient=B.sum(),
        observed=y.sum(),
        complete=np.linalg.norm(harmonic(taken)[:2]),
        deviation=np.linalg.norm(diff),
        modules=(cells >= 1.0).sum(),
        held_sites=cells.sum() - cells.max(),
        sectors=(sectors >= 1.0).sum(),
        decay=e[2] if e else None,
    )
    for tag, alt in [
        ("gain", 0.0),
        ("core", E),
        ("cloud", cloud),
        ("gamma", A),
        ("tail", tail),
        ("straight", continuation),
    ]:
        f.update(scores(alt, tag))
    return f, off, ix0


def measure(Z, beam, times, F, b, *, use_margin=True):
    if beam == "muon" or not b or F.shape[1] > 4:
        return
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    grey = F[:, 0]
    w = np.minimum(q, 2.0)
    if (grey @ w) < 15.0 or len(np.unique(ids[grey > 1.0e-9])) < minimum_pmts():
        return
    a = incoming(Z, beam, times)
    if not a:
        return
    cut = a[0]["cut"]
    axis = unit(np.array(cut["tangent"]))
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.max(N @ (x + PORT) - H) > 0.00001:
        return
    shift = axis @ (x + PORT - np.array(cut["xyz"]))
    r, k, _ = lookup(M[beam])
    ki = float(np.interp(cut["rg"] - max(0.0, cut["length"] + shift), r, k))
    if ki < k[0] + 30.0:
        return
    p, n, rev, *_ = water(beam)
    i = rev[ids]

    R = rays(p, n, x)
    K = neighbors(beam)

    def add(s):
        return np.bincount(i, weights=s, minlength=len(p))

    y = add(q * grey / GAIN)
    if np.minimum(1.0, y).sum() < minimum_pmts():
        return
    known = add(q * (1.0 - grey) / GAIN)
    B = 0.5 * (K @ (K @ y)) + 0.045 * (K @ known) + (0.12 * y.sum() + 1.0) / len(y)
    t = np.asarray(times)[g["input_indices"]] - R[2][i] * (1.388 / 29.9792458)
    live = w * F[:, b]
    order = t.argsort()
    mid = t[order[np.searchsorted(live[order].cumsum(), 0.5 * live.sum())]]
    dt = t - mid
    wt = 0.25 + 0.75 * np.exp(-0.5 * (dt / 1.8) ** 2)
    seed = add(grey * w * wt) / np.sqrt(0.15 + B)
    u = search(R, x, beam, axis, ki, y, B, seed, use_margin=use_margin)
    if not u:
        return
    note, off, whole = u
    Y = grey[:, None] * np.column_stack((off[i], whole[i]))
    c = w * Y[:, 0]
    m = max(0.001, c.sum())
    note.update(
        tag=b,
        groups=F.shape[1] - 1,
        shift=shift,
        vertex=(x + PORT).tolist(),
        with_vertex=bool(vertex),
        active=bool(Z.get("candidate")),
        time=c @ np.clip(dt, -5.0, 5.0) / m,
        rms=np.sqrt(c @ np.minimum(12.0, dt * dt) / m),
        mass=m,
        known=c @ ((K @ known)[i]) / m,
    )
    assert Y.min(initial=0.0) >= -1.0e-10 and np.max(Y - grey[:, None]) < 1.0e-8
    return note, Y
