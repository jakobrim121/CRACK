"""Test whether a secondary is supported by a connected trajectory or
a narrow field amid a broader moving source. Only measured quantities enter.
The incident assignment and the inclusive readout are held fixed.
"""

from functools import lru_cache
import numpy as np
from ..beam.beam_kink import water
from ..beam.beam_profile import profile
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.special import logsumexp


def unit(x):
    return x / np.maximum(1.0e-15, np.linalg.norm(x, axis=-1, keepdims=True))


@lru_cache(2)
def neighbors(beam):
    from .. import detector_profile

    if detector_profile.is_data():
        p = water(beam)[0]
        size = min(19, len(p))
        d, j = cKDTree(p).query(p, size)
        w = np.exp(-0.5 * (d / 15.97657) ** 2)
        w[:, 0] = 0.0
        w /= w.sum(1)[:, None]
        return csr_matrix(
            (w.ravel(), j.ravel(), np.arange(len(p) + 1) * size), shape=(len(p), len(p))
        )
    # Freeze nearest-neighbour ties to the surveyed coordinates on Fir.
    from pathlib import Path
    import hashlib

    here = Path(__file__).resolve().parents[1]
    with np.load(here / "moduleJ_survey.npz", allow_pickle=False) as t:
        if str(t["survey"]) != hashlib.sha256((here / "tubes_native.tsv").read_bytes()).hexdigest():
            raise ValueError("PMT survey and reference neighbours differ")
        return csr_matrix((t["weights"], t["indices"], t["indptr"]), shape=(1843, 1843))


def reference(W):
    # Map measured optical paths to X through the overlap of charge memberships.
    Z = W["hadron_readout"]
    g = Z["groups"]
    F = g["fractions"]
    b = Z["beam_column"]
    if not b or F.shape[1] < 3:
        return []
    Q = W["geometry_q"]
    M = Q["mixed"]
    detail = M["original_record"]
    A = M["pre_grouping"]["fractions"]
    w = np.minimum(g["charges"], 2.0)
    assoc = np.einsum("i,ijk->jk", w, np.minimum(A[:, 1:, None], F[:, None, 1:]))
    linked = {}
    s = detail.get("split")

    def original(j):
        return int(j) - int(bool(s and j > s))

    def projected(j):
        return int(assoc[original(j) - 1].argmax()) + 1

    for e in detail["edges"]:
        left = projected(e["left"])
        right = projected(e["right"])
        if left == right:
            continue
        if assoc[original(e["right"]) - 1, right - 1] < 0.5 * w @ F[:, right]:
            continue
        linked.setdefault(left, set()).add(right)
    if Z.get("applied") == "split":
        linked.setdefault(b, set()).add(F.shape[1] - 1)
    connected = {b}
    for _ in range(len(linked)):
        connected.update(j for i in list(connected) for j in linked.get(i, ()))
    prior = detail.get("marker", {}).get("prior", [])
    votes = detail.get("marker", {}).get("votes", [])
    rows = []
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        a = int(assoc[:, j - 1].argmax())
        i = a + int(bool(s and a >= s))
        rows.append(
            dict(
                j=j,
                path=j in connected,
                immediate=j in linked.get(b, ()),
                track=(i < len(prior) and prior[i] == "h"),
                consensus=bool(a < len(votes) and votes[a][0] > 0.5),
                overlap=float(assoc[a, j - 1] / max(1.0e-15, w @ F[:, j])),
            )
        )
    return rows


def alternative(vertex, pos, norm, seed, y, base):
    """Poisson profile scores for a bounded fan and a broadened conversion field.
    The seed only sets axes. All residual light and quiet tubes enter the score.
    """
    use = seed > 1.0e-10
    w = seed[use]
    w = w / w.sum()
    d = unit(pos[use] - vertex)
    u0 = unit(w @ d)
    amax = np.arccos(1 / 1.344)
    H = []
    S = []
    # The amplitude of the alternative is free. Compare each with the same
    # spatially varying pedestal from the other sources, not with a dark tank.
    mask = y > 1.0e-10
    y = y[mask]
    B = base[mask]
    n = seed.sum()

    def logp(T):
        T = T[:, mask]
        a = np.full((len(T), 1), n)
        for _ in range(6):
            a = (a * T / (B + a * T)) @ y[:, None]
        return np.log1p(a * T / B) @ y - a[:, 0]

    def normalize(A):
        return A / np.maximum(A.sum(1)[:, None], 1.0e-30)

    for offset in (0.0, 18.04, 36.08, 72.16):
        D = pos - (vertex + u0 * offset)
        r = np.maximum(1.0, np.linalg.norm(D, axis=1))
        U = D / r[:, None]
        area = np.maximum(0.0, -np.einsum("ij,ij->i", U, norm)) / r**2
        z = w @ U[use]
        M = U[use] - z
        plane = np.linalg.eigh((M.T * w) @ M)[1][:, 0]
        if z @ plane < 0:
            plane = -plane
        axes = unit(np.array([unit(z), unit(z) + plane, plane]))
        th = np.arccos(np.clip(axes @ U.T, -1, 1))
        var = 0.020**2 + (1.925**2 + 2.0**2) / r**2

        def kernel(t, s):
            v = var + s * s
            return normalize(area * np.exp(-0.5 * (th - t) ** 2 / v) / np.sqrt(v))

        if offset == 0:
            T = th[:, use]
            ix = T.argsort(1)
            c = w[ix].cumsum(1)

            def Q(x):
                return T[np.arange(3), ix[np.arange(3), np.minimum((c < x).sum(1), len(w) - 1)]][
                    :, None
                ]

            t = np.clip(Q(0.5), 0.01, amax)
            sigma = np.clip(0.5 * (Q(0.84) - Q(0.16)), 0.0, np.minimum(t / np.sqrt(3.0), amax - t))
            # Broadening and the projection of a finite track pull the median
            # opening inwards. Use the measured quantiles for both path ends.
            for f in (0.5, 1.0, 1.5):
                H.extend(logp(kernel(t, f * sigma)))
        tail = kernel(amax, np.deg2rad(22.0))
        for a in (3.0, 7.0, 14.0):
            direct = kernel(amax, np.deg2rad(a))
            for f in (0.25, 0.75):
                S.extend(logp(f * direct + (1 - f) * tail))
    h = logsumexp(H) - np.log(len(H)) - np.log(max(1.0, n))
    e = logsumexp(S) - np.log(len(S))
    return float(h), float(e)


def diagnose(W, beam, tt):
    if beam == "muon":
        return []
    rows = reference(W)
    if not rows:
        return []
    Z = W["hadron_readout"]
    g = Z["groups"]
    F = g["fractions"]
    b = Z["beam_column"]
    q = g["charges"]
    ids = g["pmt_ids"]
    p, norm, rev, *_ = water(beam)
    ix = rev[ids]
    assert np.min(ix) >= 0
    fit = profile(ids, q, F[:, [0, b]], beam)
    vertex = np.array([0.0, 0.0, fit[1][0]])
    D = W["geometry_q"]["mixed"]["original_record"]
    entry = D.get("entry")
    if entry and D.get("physical") == D.get("beam_before") and entry.get("end_cm") is not None:
        vertex = np.asarray(entry["end_cm"]) + [0.0, 0.0, 134.8763]
    field = np.zeros((len(p), F.shape[1]))
    np.add.at(field, ix, np.minimum(2.0, q)[:, None] * F)
    y = np.maximum(0.0, field.sum(1) - field[:, b])
    K = neighbors(beam)
    times = (
        np.asarray(tt)[g["input_indices"]]
        - 1.388 * np.linalg.norm(p[ix] - vertex, axis=1) / 29.9792458
    )
    for row in rows:
        j = row["j"]
        u = field[:, j]
        m = u.sum()
        unclaimed = np.maximum(0.0, y - u)
        base = 0.9 * (K @ unclaimed) + (0.1 * unclaimed.sum() + 1.0) / len(p)
        h, e = alternative(vertex, p, norm, u, y, base)
        w = np.minimum(2.0, q) * F[:, j]
        avg = w @ times / m
        var = w @ ((times - avg) ** 2) / m
        row.update(
            h=h,
            e=e,
            mass=float(m),
            pe=float(q @ F[:, j]),
            coherence=float(u @ (K @ u) / m),
            around=float(u @ (K @ unclaimed) / m),
            capped=float(m / (q @ F[:, j])),
            width_ns=float(np.sqrt(max(0.0, var))),
        )
    return rows


def select(G, b, keep):
    if not b or all(keep.values()):
        return G, b
    lost = [j for j, k in keep.items() if not k]
    assert b not in lost
    live = [j for j in range(G.shape[1]) if j not in lost]
    A = G[:, live].copy()
    A[:, 0] += G[:, lost].sum(1)
    j = live.index(b)
    assert np.array_equal(G[:, b], A[:, j]) and np.allclose(A.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
    return A, j
