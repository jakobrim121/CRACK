"""Compare uncovered, high-occupancy light with an independent secondary.
For a Poisson mean mu, E[min(2,N)] = 2 - (2 + mu) exp(-mu). The grey
component is observed unassigned charge, not the residual of a particular truth.
"""

import numpy as np
from ..sharing.secondary_yield import policies as tested
from ..views.network_view import select
from ..views.bracket_view import split


def policies(s, u, c):
    assert s["j"] == u["j"] == c["j"]
    a = tested(s, c)
    S = a["absoluteS"]
    G = a["guardS"]
    p = s["path"]
    o = s["from_X"]
    loc = s["coherence"] > s["around"]
    direct = s["h"] > s["e"]
    A = u["signal"]
    H = u["grey"]
    C = u["blur"]
    e = H - C
    B = u["cap_other"]
    mu = u["track"]
    total = u["total"]
    # Treat one excess unresolved photon per site as a reference. Compare
    # with effective occupancy, compound variance and a single track scale.
    support = A > H
    unseen = A > e
    single = 1.0 > H
    excess = 1.0 > e
    field = total < mu

    stat = A + 1 > H
    expected = 2.0 - (2.0 + mu) * np.exp(-mu)
    thick = total * expected > mu * (A + B)
    viable = p or o or direct
    X = p or o
    anyhit = p or o or S
    R = a["looseS"]
    K = a["concurS"]
    Y = a["eitherS"]
    return dict(
        peakY=S and unseen,
        photonY=S and single,
        excessY=S and excess,
        varianceY=S and stat,
        energyY=S and (support or field),
        denseY=S and (support or not thick),
        mixedY=S and (support or (not thick and loc)),
        thinY=S and (support or (p and not thick)),
        floorY=S and (support or (unseen and loc)),
        boundY=S and (support or (field and loc)),
        neighborY=S and (support or (unseen and p)),
        outsideY=S and (support or (single and loc)),
        directY=viable and support,
        trackY=X and support,
        guardY=G and support,
        flatY=R and support,
        concurY=K and support,
        clockY=Y and support,
        acceptedY=anyhit and support,
        lightY=(p or loc or direct) and support,
        efieldY=(p or loc or direct) and unseen,
        claimY=anyhit and unseen,
        globalY=(G or S) and support,
        allY=support,
        atomY=(S or (X and loc)) and single,
        weakY=G and single,
        lowerY=G and unseen,
        looseY=R and unseen,
        aloneY=unseen and G and (p or loc or field),
        noiseY=(p or o or direct) and H < np.sqrt(max(A, 0.0)),
        backY=G and H < np.sqrt(max(A, 0.0)),
        rayY=(p or o or direct) and (single if p else support),
        scarceY=(p or o or direct) and (unseen if p else support),
        shieldY=G and (support or (p and single)),
        wideY=(S and unseen) or (G and support),
    )


def projection(F, b, rows, checks, surface, first, mode):
    view = {s["j"]: policies(s, u, c)[mode] for s, c, u in zip(rows, checks, surface, strict=True)}
    A, t = select(F, b, view)
    if first is not None:
        A = split(A, t, first)
    return A, t
