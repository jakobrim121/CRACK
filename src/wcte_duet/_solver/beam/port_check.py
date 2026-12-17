"""Use the incoming aperture to break ambiguous measured track identities.
A reported first turn locks its two endpoints. Never renumber or merge groups.
"""

import numpy as np
from ..light.sector_field import infer, alternatives


def hypotheses(A, beam, times):
    if beam == "muon" or A["mixed"]["turns"] or A["count"] < 2:
        return {}
    from .beam_profile import response
    from .beam_kink import water

    g = A["groups"]
    F = g["fractions"]
    b = A["beam_column"]
    q = g["charges"]
    ids = g["pmt_ids"]
    tt = times[g["input_indices"]]
    trial = infer(ids, q, tt, beam)
    options = alternatives(F, b, q, ids, trial)
    if "retag" not in options:
        return {}
    j = options["retag"][1]
    conf = "confirm" in options
    T, L, R, rev = response(beam)
    xyz = water(beam)[0]
    w = np.minimum(q, 2.0)[:, None] * F[:, [b, j]]
    ell = rev[ids]
    Q = np.zeros((len(xyz), 2))
    np.add.at(Q, ell, w)
    mass = Q.sum(0)
    prob = Q / np.maximum(1.0e-16, mass)
    affinity = np.sqrt(np.maximum(0.0, prob)).T @ T
    lead = affinity.argmax(1)
    top = affinity.max(1)
    x, y, z = xyz[ell].T
    phi = np.arctan2(y, x)
    # A later co-propagating segment starts inside the entrance rim and sees
    # a smaller cone as its speed falls. Test radial order in opposing sectors.
    theta = np.arctan2(np.hypot(x, y), z)
    sector = np.floor((phi / np.pi + 1.0) * 4.0).astype(int) % 8
    octs = np.eye(8)[sector]
    support = w.T @ octs
    radii = ((w.T * theta) @ octs) / np.maximum(1.0e-12, support)
    valid = support.min(0) >= 1.0
    exterior = bool(valid.sum() >= 4 and np.median((radii[1] - radii[0])[valid]) > 0.0)
    # A diffuse or downstream image can overlap the beam. Compare each one
    # with its own best finite, stopping trajectory from the port.
    affinity_ok = bool(top[1] > top[0])
    better = bool(
        np.min([*mass]) > 0.0 and (top[1] - top[0]) > np.sqrt(1.0 / mass[0] + 1.0 / mass[1])
    )
    # Timing comparison at the entry aperture compensates for detector position.
    # Photons from a second particle can reach the PMTs later even at a similar radius.
    dt = tt - 1.388 * np.linalg.norm(xyz[ell], axis=1) / 29.9792458
    t = np.argsort(dt)
    median = dt[t[np.argmax(np.cumsum(w[t], axis=0) >= 0.5 * mass, axis=0)]]
    earlier = bool(median[1] <= median[0])
    tests = dict(
        openQ=True,
        confirmQ=conf,
        geometryQ=affinity_ok,
        contrastQ=better,
        radialQ=exterior,
        earlyQ=earlier,
        jointQ=affinity_ok and exterior,
        timeQ=affinity_ok and earlier,
        lockedQ=affinity_ok and conf,
        bothQ=conf and earlier,
        consistentQ=better and (earlier or exterior),
    )
    return dict(
        candidate=int(j),
        original=int(b),
        tests=tests,
        a=top.tolist(),
        length=L[lead].tolist(),
        residual=median.tolist(),
        mass=mass.tolist(),
        exterior=exterior,
    )


def check(A, beam, times, rule):
    from ..views.incident_view import estimate_column

    opt = hypotheses(A, beam, np.asarray(times))
    if not opt or not opt["tests"][rule]:
        return A
    j = opt["candidate"]
    assert not A["turns"] and j != A["beam_column"]
    return dict(
        A,
        beam_column=j,
        incident=estimate_column(A["groups"], j),
        endpoint_estimates=None,
        prior_incident=A["incident"],
        port_review=opt,
    )
