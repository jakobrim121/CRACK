"""Search the measured readout outside the current 15 ns mode.
Only time differences enter. The simulation reference clock is unavailable.
"""

from wcte_duet.settings import minimum_pmts
from . import detector_profile
from functools import lru_cache
import numpy as np


@lru_cache(1)
def survey():
    v = detector_profile.tubes()
    raw = v[:, 0].astype(int) - 1
    ids = (100 * v[:, 1] + v[:, 2] - 1).astype(int)
    assert len(set(raw)) == len(raw) and len(set(ids)) == len(ids)
    mp = np.full(raw.max() + 1, -1, int)
    mp[raw] = ids
    pp = np.full((ids.max() + 1, 3), np.nan)
    pp[ids] = v[:, 3:6] - [0.0, -42.476249695, -134.8763]
    return mp, pp


def mode(t, q):
    anchor = t.min()
    t = t - anchor
    order = np.argsort(t, kind="stable")
    z = t[order]
    w = np.minimum(q[order], 2.0)
    densities = np.empty_like(z)
    for i in range(0, len(w), 256):
        densities[i : i + 256] = np.exp(-0.5 * (z[i : i + 256, None] - z[None]) ** 2) @ w
    mid = z[np.argmax(densities)]
    use = abs(z - mid) <= 1.0
    return float(np.average(z[use], weights=w[use]) + anchor)


def select(ids, q, t, ix, space):
    mapped, pos = survey()
    ids = np.asarray(ids, dtype=int)
    if space == "wcsim":
        ids = np.where(
            (ids >= 0) & (ids < len(mapped)), mapped[np.clip(ids, 0, len(mapped) - 1)], -1
        )
    else:
        assert space == "wcte"
    ok = (ids >= 0) & (ids < len(pos)) & np.isfinite(pos[np.clip(ids, 0, len(pos) - 1), 0])
    q = np.asarray(q, float)
    t = np.asarray(t, float)
    ok &= (q > 0) & np.isfinite(q) & np.isfinite(t)
    if not len(ix):
        return {}, None
    m = t[ix]
    out = {}
    e = None
    for side, outside in [("early", t < m.min() - 30.0), ("late", t > m.max() + 30.0)]:
        j = np.flatnonzero(ok & outside)
        note = dict(outside=len(j))
        if len(j) >= 4:
            stamp = mode(t[j], q[j])
            take = j[(t[j] >= stamp - 8.0) & (t[j] < stamp + 7.0)]
            u = ids[take]
            w = np.minimum(q[take], 2.0)
            loc = pos[u]
            r = np.linalg.norm(loc, axis=1)
            # An early time front consistent with light travelling from the port.
            dt = t[take] - r * (1.388 / 29.9792458)
            w0 = np.bincount(u // 100, weights=w)
            forward = (loc[:, 2] / r) > 0.60
            note.update(
                n=len(take),
                sites=len(np.unique(u)),
                modules=len(np.unique(u // 100)),
                pe=q[take].sum(),
                gap=abs(np.median(m) - stamp),
                capped=w.sum(),
                held=w.sum() - w0.max(),
                port=np.sum(w * forward),
                front=np.sum(w * (np.abs(dt - np.median(dt)) < 2.5)),
            )
            if side == "early" and len(take) >= 4:
                e = np.column_stack([take, u, q[take], t[take]])
                note["lo"] = stamp - 8.0
        out[side] = note
    return out, e


def earlier(a):
    x = a.get("early", {})
    return (
        x.get("sites", 0) >= minimum_pmts()
        and x.get("modules", 0) >= 3
        and x.get("held", 0.0) >= 5.0
    )
