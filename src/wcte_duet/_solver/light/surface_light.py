"""Compare a secondary's supporting area with the neighbouring light budget.
Evaluate one trajectory against a separate source, including the uncapped pedestal.
Units cm and photoelectrons. All rates exclude the beam and the PMT being tested.
"""

import numpy as np
from ..beam.beam_kink import water
from ..beam.beam_profile import profile
from ..views.network_view import neighbors, select
from ..views.radiance_view import PORT, GAIN, COEF, cap
from ..sharing.secondary_yield import policies as tested
from ..views.bracket_view import split


def measure(result, beam):
    W = result["baseline"]
    rows = result["secondary_evidence"]
    if not rows or beam == "muon":
        return []
    b = W["beam_column"]
    g = W["groups"]
    q = g["charges"] / GAIN
    F = g["fractions"]
    pos, norm, rev, *_ = water(beam)
    i = rev[g["pmt_ids"]]
    m = len(pos)
    origin = result.get("candidate") or result.get("first_vertex")
    if origin:
        vertex = np.array(origin["vertex_cm"]) - PORT
    else:
        vertex = np.array([0.0, 0.0, profile(g["pmt_ids"], g["charges"], F[:, [0, b]], beam)[1][0]])
    D = pos - vertex
    L = np.maximum(1.0, np.linalg.norm(D, axis=1))
    cosine = -(norm * D).sum(1) / L
    # For a long straight track with constant beta, the angular Jacobian is
    # sin(theta)/L. Evaluate the local surface brightness at the vertex range.
    # This is a proxy, not a ceiling. Later emission can be closer to a PMT.
    mu = COEF / (2.0 * np.pi) * cap(cosine) * L / (L * L + 100.0)
    K = neighbors(beam)

    def pool(z):
        y = np.zeros((m, F.shape[1]))
        np.add.at(y, i, z[:, None] * F)
        return y

    pe = pool(q)
    area = pool(np.minimum(g["charges"], 2.0))
    total = np.maximum(0.0, pe.sum(1) - pe[:, b])
    occ = np.maximum(0.0, area.sum(1) - area[:, b])
    p = K @ total
    u = K @ occ
    v = K @ pe
    a = K @ area
    single = K @ mu
    out = []
    for s in rows:
        j = s["j"]
        x = area[:, j]
        w = x / x.sum()
        own = v[:, j]
        other = np.maximum(0.0, p - own)
        free = v[:, 0]
        # Compare charge and area consistently, then swap the statistic to test
        # whether excess intensity between bright sites belongs to an EM halo.
        signal = w @ a[:, j]
        neighbour = w @ other
        span = w @ single
        # Quasi-Poisson occupancy. Approximate per-channel overlap with a sum
        # of exposed sites rather than the total PE in a bright patch.
        occ1 = -np.expm1(-pe[:, j])
        bg = np.maximum(0.0, total - pe[:, j])
        support = K @ occ1
        ped = K @ (-np.expm1(-bg))
        covered = np.maximum(0.0, support - ped) @ occ1
        out.append(
            dict(
                j=j,
                signal=signal,
                own=w @ own,
                halo=neighbour,
                grey=w @ free,
                total=w @ p,
                track=span,
                cap_other=w @ (u - a[:, j]),
                blur=w @ a[:, 0],
                occupied=w @ support,
                open=w @ ped,
                isolated=covered,
                vertex=w @ mu,
                bright=w @ np.maximum(0.0, p - single),
                noise=w @ np.sqrt(np.maximum(0.0, single)),
                excess=w @ np.maximum(0.0, own - single),
            )
        )
    return out


def policies(s, u, c):
    assert s["j"] == u["j"] == c["j"]
    a = tested(s, c)
    S = a["absoluteS"]
    G = a["guardS"]
    p = s["path"]
    o = s["from_X"]
    local = s["coherence"] > s["around"]
    sharp = u["own"] > u["halo"]
    budget = u["signal"] > u["halo"]
    dark = u["signal"] > u["grey"]
    fog = u["total"] <= u["track"]
    mild = u["bright"] < u["signal"]
    mass = u["own"] < u["track"]
    clean = u["occupied"] > u["open"]
    broad = u["halo"] <= u["noise"]
    return dict(
        areaU=S and local,
        fieldU=S and sharp,
        isolatedU=S and clean,
        rawU=S and budget,
        hazeU=S and dark,
        exposedU=S and broad,
        rateU=S and fog,
        selfU=S and mass,
        excessU=S and mild,
        doubleU=S and (local or fog),
        pathU=S and (p or budget),
        greyU=S and (p or dark),
        bareU=S and (p or fog),
        budgetU=S and (budget or fog),
        strongU=S and (budget if not p else local),
        independentU=S and (budget if not p else dark),
        greyPathU=S and (dark or (p and local)),
        aroundU=S and (budget or (p and local)),
        boundedU=S and (fog or (p and local)),
        gentleU=G and (budget or (p and local)),
        gareaU=G and local,
        glowU=G and (budget or fog),
        freshU=p or (budget and (o or s["h"] > s["e"])),
        lightU=budget or (p and local),
        solidU=p or (budget and (o or S)),
        rateG=G and (p or fog),
        rawG=G and (p or budget),
        candU=(p or o or S) and (budget or (p and local)),
    )


def projection(F, b, rows, checks, surface, first, mode):
    view = {s["j"]: policies(s, u, c)[mode] for s, c, u in zip(rows, checks, surface, strict=True)}
    A, t = select(F, b, view)
    if first is not None:
        A = split(A, t, first)
    return A, t
