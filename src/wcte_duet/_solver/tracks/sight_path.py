"""Unknown scatter inside any measured secondary arm. Infer its upstream
vertex from the fitted trajectory or an adjacent optical segment. Integrate
over the same stopping lengths under the smooth and broken hypotheses.
"""

from .relay_track import (
    vertices,
    incoming,
    origin_fit,
    water,
    PORT,
    GAIN,
    neighbors,
    occupancy,
    rays,
)
from ..beam.follow_arm import grid, basis
from ..light.sight_transport import fit_at, check
from ..ring_geometry import towall_cm
from scipy.special import logsumexp
import numpy as np


def trial(g, F, j, frame, op):
    if not 0.0 < op < 0.9:
        return []
    extent = float(towall_cm(frame[0], frame[1][:, 2])[0])
    starts = []
    for sp in ("pion", "proton"):
        for v in grid(g, j, frame, op, sp):
            if np.isfinite(v[0]):
                starts.append(v)
    if not starts:
        return []
    seen = set()
    tests = []

    def probe(sp, L, R):
        if not 12.0 <= L <= min(R, extent):
            return
        k = sp, round(L, 3), round(R, 3)
        if k in seen:
            return
        seen.add(k)
        a = {}
        proposal = fit_at(dict(groups=g, beam_column=j, count=F.shape[1] - 1), sp, (L, R), a, frame)
        if a:
            tests.append((a, proposal, sp, frame))

    for kind in ("pion", "proton"):
        chosen = [z for z in sorted(starts) if z[-1] == kind]
        for _, L, R, quality, sp in chosen[:3]:
            probe(sp, L, R)
    if not tests:
        return []
    # Re-examine neighboring lengths even if the best smooth seed had
    # little evidence for a scatter. The maximum need not be shared.
    for sp in ("pion", "proton"):
        group = [z for z in tests if z[2] == sp]
        if not group:
            continue
        a, v, kind, _ = max(
            group,
            key=lambda t: t[0]["null"] + max(0.0, t[1][1]["evidence"]) if t[1] else t[0]["null"],
        )
        for offset in (-6.0, -3.0, 3.0, 6.0):
            probe(kind, a["length"] + offset, max(a["water"], a["length"] + offset))
    return tests


def measure(Z, beam, times, F, b, I=None):
    if not b or beam == "muon" or not 3 <= F.shape[1] <= 5:
        return
    g = dict(Z["groups"], fractions=F)
    q = g["charges"]
    ids = g["pmt_ids"]
    w = np.minimum(q, 2.0)
    p, n, rev, *_ = water(beam)
    ix = rev[ids]
    K = neighbors(beam)

    def add(x):
        return np.bincount(ix, weights=x, minlength=len(p))

    known = add(q * (1.0 - F[:, 0]) / GAIN)
    entry = incoming(Z, beam, times)
    if not entry:
        return
    origins = vertices(Z, beam, entry[0]["cut"], ids, F, b, q, ix, known, p, n, K)
    if not origins:
        return
    candidates = []
    tracks = 0
    fit_count = 0
    for j in range(1, F.shape[1]):
        if j == b or w @ F[:, j] < 30.0 or len(np.unique(ids[F[:, j] > 1.0e-10])) < 30:
            continue
        m = add(q * F[:, j] / GAIN)
        weight = add(w * F[:, j])
        B = 0.35 * (K @ (K @ m)) + 0.03 * (K @ known) + (0.15 * m.sum() + 1.0) / len(p)
        pool = []
        for x, parent, ki, axis, j0, L, support in origins:
            if j0 == j:
                continue
            result = origin_fit(rays(p, n, x), weight, m, B)
            if not result:
                continue
            ll, u, a, s, sp, amp = result
            if s < 5.0 or not np.isfinite(ll):
                continue
            pool.append((ll, x, u, a, j0))
        if not pool:
            continue
        tracks += 1
        pool.sort(key=lambda h: -h[0])
        out = []
        for ll, x, u, a, j0 in pool[:2]:
            out.extend(trial(g, F, j, basis(x + PORT, u), a))
        if not out:
            continue
        fit_count += len(out)
        ok = [t for t in out if t[1] and t[1][1]["inside"] and t[1][1]["bracketed"]]
        if not ok:
            continue

        def score(t):
            return t[0]["null"] + t[1][1]["evidence"]

        row, (left, v), kind, frame = max(ok, key=score)
        first = max(z[0]["null"] for z in out)
        ratio = score((row, (left, v))) - first
        avg = logsumexp([score(t) for t in ok]) - logsumexp([z[0]["null"] for z in out])
        test = check(dict(groups=g, beam_column=j, count=F.shape[1] - 1), kind, v, "whole", frame)
        if not test:
            continue
        right = F[:, j] - left
        if left.min() < -1.0e-9 or right.min() < -1.0e-9:
            raise ValueError("charge")
        s1, h1, e1 = occupancy(ix, q, left)
        s2, h2, e2 = occupancy(ix, q, right)
        if min(s1, s2) < 10.0:
            continue
        dt = (
            np.asarray(times)[g["input_indices"]]
            - np.linalg.norm(p[ix] + PORT - np.asarray(v["vtx"]), axis=1) * 1.388 / 29.9792458
        )

        def t0(a):
            weights = w * a
            sort = dt.argsort()
            mid = dt[sort[np.searchsorted(weights[sort].cumsum(), 0.5 * weights.sum())]]
            return mid, np.sqrt(
                weights @ np.minimum(16.0, (dt - mid) ** 2) / max(0.001, weights.sum())
            )

        firsttime, rms1 = t0(left)
        lasttime, rms2 = t0(right)
        z = dict(
            v,
            j=j,
            groups=F.shape[1] - 1,
            tag=b,
            sp=kind,
            alt=ratio,
            average=avg,
            start=frame[0].tolist(),
            later=np.linalg.norm(frame[0] - PORT - origins[0][0]) > 1.0,
            attempts=len(out),
            eligible=len(ok),
            consistency=test["direction"],
            whole=test["bf"],
            held=test["independent"],
            min_pe=min(w @ left, w @ right),
            pmt1=s1,
            pmt2=s2,
            prob=min(e1, e2),
            delay=abs(firsttime - lasttime),
            rms=max(rms1, rms2),
        )
        candidates.append((z, left))
    if not candidates:
        return
    return dict(
        tag=b, rows=[r for r, u in candidates], tried=tracks, fits=fit_count
    ), np.column_stack([u for r, u in candidates])
