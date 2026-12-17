"""Check a candidate first boundary by comparing complete paths to shorter
ones, two-body decay and re-scattering. Localize in the original survey frame.
Only the measured PMT arrays, candidate beam fractions and species enter.
"""

from ..ring_geometry import assess
from ..views.radiance_view import PORT
from ..views.network_view import neighbors
from ..tracks.abrupt_path import (
    source,
    PITCH,
    water,
    rank,
    basis,
    Path,
    optimize,
    material,
    theta,
    GAIN,
    PION,
    PROTON,
    MU,
)
from ..light.pulse_law import Receivers
from ..tracks.edge_track import module
import numpy as np


def compare(sp, q, ids, obs, kink, F, b, inv):
    dist = kink["depth"]
    L = kink["length"]
    R = kink["rg"]
    mass = PION if sp == "pion" else PROTON
    p, n, rev, *_ = water(sp)
    h = rev[ids]
    mod = module(sp)
    y = np.bincount(h, weights=q / GAIN, minlength=len(p))
    X = basis(sp, y)
    # Retain the measured field of independently reconstructed columns
    # as the local nuisance pattern. Smooth across neighbouring tubes
    # to avoid a delta-function at a detected PE.
    rest = np.maximum(0.0, 1.0 - F[:, b])
    z = np.bincount(h, weights=q * rest / GAIN, minlength=len(p))
    K = neighbors(sp)
    X[:, 1] = K @ (0.75 * z + 0.25 * y)
    law = Receivers(y * GAIN)
    curve, E, W, V = material(mass)
    full = inv["full"]
    cut = inv["cut"]
    depth = full["length"]
    # Do not extrapolate generated beam momenta. Test the optical estimates
    # for natural stopping, an interrupted tail and a much earlier end.
    ranges = []

    def add(kind, l, r):
        if 5.0 <= l <= r <= curve[-1] and l <= 294.0:
            if any(abs(l - a) < 0.8 and abs(r - u) < 0.8 for _, a, u in ranges):
                return
            ranges.append((kind, l, r))

    for j in [-1.0, 0.0, 1.0]:
        x = depth + j * 0.65 * PITCH
        add("stop", x, x)
    add("stop", L, L)
    add("cut", cut["length"], cut["rg"])
    for frac in [-0.75, 0.0, 0.75]:
        l = L + frac * PITCH
        add("cut", l, max(R, l + PITCH))
    for frac in [-0.5, 0.0, 0.5]:
        l = dist + frac * PITCH
        add("first", l, max(R, l + PITCH))
        add("first", l, max(full["rg"], l + PITCH))
    # The exact normalized path includes translation and detector
    # acceptance variation. Keep at most the two best paths per family.
    options = {}

    def offer(kind, T, v, j=None, cost=0.0, more=0.0, desc=None):
        if not np.isfinite(v["score"]):
            return
        value = v["score"] - cost
        t = (value, kind, T, v, j, more, desc)
        s = options.setdefault(kind, [])
        s.append(t)
        s.sort(key=lambda u: -u[0])
        del s[2:]

    for kind, l, r in ranges:
        model = source(sp, l, r - l)
        v = model.optimize(y, X, model.sig, steps=8)
        offer(kind, model, v, more=r - l)
    if "stop" not in options or "first" not in options:
        return
    for fam in ("stop", "cut"):
        for _, _, T, f, _, more, _ in list(options.get(fam, [])):
            order = np.argsort(abs(T.knots - dist))
            for j in order[:2]:
                if abs(T.knots[j] - dist) > max(2.0 * PITCH, T.R / T.d):
                    continue
                rem = T.R + more - T.knots[j]
                ki = np.interp(rem, curve, E)
                sd = np.clip(70.0 / np.sqrt(ki * (2.0 * mass + ki)), 0.02, 0.24)
                sig = T.sig.copy()
                part = slice(4 + 2 * j, 6 + 2 * j)
                sig[part] = np.hypot(sig[part], sd)
                fit = T.optimize(y, X, sig, f["point"], steps=9)
                offer("turn", T, fit, int(j), np.log(T.d), more)
            if fam == "stop" and sp == "pion":
                choices = list(rank(T, f, y))
                r = optimize(Path(sp, T.R), f, y, X, choices, "decay", 3)
                if r:
                    note, v, desc = r
                    offer(
                        "decay", T, v, int(desc["j"]), note["phase_cost"] + np.log(T.d), 0.0, desc
                    )
    best = {k: z[0] for k, z in options.items() if z}
    if "turn" not in best:
        return
    null = max([best[k] for k in ("stop", "cut") if k in best], key=lambda o: o[0])
    # An unconstrained stopping or interrupted alternative can end near
    # the same first-vertex guess. Include that agreement in the comparison.
    alt = max([best[k] for k in ("first", "turn", "decay") if k in best], key=lambda o: o[0])

    def project(fit):
        val, key, T, f, j, more, d = fit
        idx, pm, g, rate, iv, r, c, xyz, U = f["data"]
        split = T.cut[j] if j is not None else T.k
        pre = idx < split
        if key == "decay":
            good = d["opening"][idx] >= np.where(
                pre, theta(mass, E[0] + 30.0), theta(MU, material(MU)[1][0] + 30.0)
            )
        else:
            good = T.opening[idx] >= theta(mass, E[0] + 30.0)

        def take(pick):
            return np.bincount(pm[pick], weights=rate[pick], minlength=len(p)) * f["amp"] / f["v"]

        A, B, a, u = [take(s)[h] for s in (pre, ~pre, pre & good, (~pre) & good)]
        dep = T.knots[j] if j is not None else T.R
        angle = (
            np.degrees(np.arccos(np.clip(U[split - 1] @ U[split], -1.0, 1.0)))
            if j is not None
            else 0.0
        )
        w = np.minimum(2.0, q)

        def overlap(x, v):
            return 2.0 * (w @ np.minimum(x, v)) / max(0.01, w @ (x + v))

        geo = {}
        if j is not None:
            left, right = U[split - 1], U[split]
            vertex = xyz[split] + PORT - 0.5 * T.ds * right
            shift = f["point"][-4]
            op = T.kopen[j]
            theta0, theta1 = (
                [d[k] + shift for k in ("incoming", "outgoing")] if d else [op + shift, op + shift]
            )
            try:
                fields = assess(
                    vertex, left, right, np.degrees(theta0), np.degrees(theta1), disks=False
                )
                geo = dict(
                    pitch=fields["score"],
                    fraction=min(fields["covered_in"], fields["covered_out"]),
                    wall=fields["L_in_cm"],
                )
            except ValueError:
                geo = dict(pitch=-1.0, fraction=-1.0, wall=-1.0)
        else:
            # Under an unbroken track, determine which reconstructed
            # part lies before the candidate junction. No extra kick.
            early = (idx + 0.5) * T.ds < dist
            AA, BB = take(early)[h], take(~early)[h]
            geo = dict(pre=overlap(AA, obs), post=overlap(BB, F[:, b] - obs))
        return (
            dict(
                **geo,
                kind=key,
                depth=dep,
                angle=angle,
                agreement=abs(dep - dist),
                length=T.R,
                extra=more,
                overlap=overlap(A + B, F[:, b]),
                early=overlap(A, obs),
                late=overlap(B, F[:, b] - obs),
                coverage=q @ (A + B) / q.sum(),
                inc=q @ a,
                out=q @ u,
                amp=f["amp"],
                support=[np.minimum(1.0, q * s / GAIN).sum() for s in (a, u)],
            ),
            np.column_stack([A, B, a, u]),
        )

    flags = {}
    sheets = []
    for key, fit in [
        ("null", null),
        ("winner", alt),
        ("jump", best["turn"]),
        ("short", best["first"]),
        ("lepton", best.get("decay")),
    ]:
        if not fit:
            continue
        meta, A = project(fit)
        meta["score"] = fit[0] - null[0]
        log, oc = law.split(null[3]["v"], fit[3]["v"])
        bright = fit[3]["v"] > null[3]["v"]
        blocks = np.bincount(mod, weights=log)
        meta.update(
            pulse=log.sum(),
            held=log.sum() - blocks.max(),
            occ=oc.sum(),
            mark=log.sum() - oc.sum(),
            bright=log[bright].sum(),
            dark=log[~bright].sum(),
        )
        meta["column"] = 1 + len(sheets) * 4
        flags[key] = meta
        sheets.append(A)
    return flags, np.column_stack([obs, *sheets])


def eligible(r):
    return (
        "light_evidence" in r
        and "all_linear" in r
        and r["shape"] >= 0.7
        and r["ambient"] <= 0.2
        and max(r["excess"], r["deficit"]) < 3.0
        and min(r["global_bf"], r.get("all_bf", r["all_linear"])) < 2.0 * np.log(19.0)
    )
