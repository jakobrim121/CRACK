"""First-track inference using conditional illumination in a shared pulse.
Compute charge budgets in PE, and a separate light-cone and arrival check.
Change only the first group and the unassigned share. No other group can change.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .beam_profile import profile
from .beam_kink import water
from ..views.network_view import neighbors
from ..views.radiance_view import GAIN, PORT
from ..views.ranging_view import solve


def estimates(Z, beam, times):
    b = Z["beam_column"]
    if not b or beam == "muon":
        return None
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    t = np.asarray(times)[g["input_indices"]]
    F = g["fractions"]
    primary = F[:, b]
    room = F[:, 0]
    available = primary + room
    if len(np.unique(ids[primary > 1.0e-10])) < minimum_pmts():
        return
    v, L, R = profile(ids, q, F[:, [0, b]], beam)
    L = L[0]
    R = R[0]
    p, norm, rev, ran, var, theta = water(beam)
    i = rev[ids]
    n = len(p)
    K = neighbors(beam)

    def pool(z):
        return np.bincount(i, weights=z, minlength=n)

    rate = q / GAIN
    tagged = pool(primary * rate)
    if tagged.sum() < 5:
        return
    # A profile truncated where the particle is 30 MeV above threshold
    # and a second endpoint measured by the global vertex fit.
    from ..views.ranging_view import optics

    r0 = np.interp(theta[0], optics(beam)[2], optics(beam)[0])
    edge = Z.get("candidate") or Z.get("first_vertex")
    l2 = float(np.linalg.norm(np.array(edge["vertex_cm"]) - PORT)) if edge else L
    l2 = max(2.0, min(R, l2))
    trial, x, _ = solve(beam, tagged, L, R + r0, True)
    if abs(L - l2) > 2.0:
        other, y, _ = solve(beam, tagged, l2, R + r0, True)
    else:
        y = x
    local = K @ tagged
    low = np.minimum(x, y)
    high = np.maximum(x, y)
    # Competing unknown light in nearby tubes and in the overall detector.
    # Exclude all nonprimary groups, as their owned PE is outside the budget.
    unknown = pool(rate * room)
    diffuse = (unknown.sum() + 1.0) / n
    halo = 0.9 * (K @ unknown) + 0.1 * diffuse
    base = K @ pool(rate * (1.0 - primary))
    # Pointing to the endpoint approximates the direct wavefront. Pulse
    # jitter grows at small charge. The clock origin is a weighted median.
    vertex = np.array(trial["xyz"]) - PORT
    res = t - 1.388 * np.linalg.norm(p[i] - vertex, axis=1) / 29.9792458
    weight = np.minimum(q, 2.0) * primary * low[i] / (1.0 + low[i])
    order = res.argsort()
    offset = res[order[np.searchsorted(weight[order].cumsum(), 0.5 * weight.sum())]]
    width = (1.5**2 + 2.1**2 / np.maximum(q, 0.25)) / 2.355**2 + 0.5**2
    prompt = np.exp(-0.5 * (res - offset) ** 2 / width)
    # Observed count at this PMT and two independent estimates of how many
    # primary photons can plausibly be present. Allow a gain excursion and
    # 20 percent calibration variation before transferring excess to grey.
    expected = 1.2 * np.maximum(high, local)
    ceiling = expected + 2.0 * np.sqrt(1.0 + expected * (1.0 + 1.0 / 5.113466869))
    huge = np.maximum(0.0, tagged - ceiling)
    envelope = primary * (1.0 - (huge / np.maximum(1.0e-9, tagged))[i])
    near = low / (low + halo)
    shape = np.sqrt(low * local)
    spatial = shape / (shape + halo)
    rate_hi = np.maximum.reduce([x, y, local])
    outside = rate_hi / (rate_hi + halo)
    # The incident assignment often wins even in a mixed pulse. Subtract
    # competitor light from pulses with enough PE to support two sources.
    # Limit removal to the predicted residual at this PMT.
    budget = pool(rate * available)
    slack = np.maximum(0.0, budget - 1.0)
    removable = np.minimum((np.maximum(0.0, halo - unknown)), slack)
    background = primary * (1.0 - np.minimum(1.0, removable / np.maximum(1.0e-9, tagged))[i])
    spare = room * np.clip(
        (np.minimum(low, local) - tagged)[i] / np.maximum(rate, 1.0e-8), 0.0, 1.0
    )
    weight0 = prompt * np.minimum(near, spatial)[i]
    firm = (weight0 > 0.50) & (low[i] > base[i]) & (local[i] > base[i])
    loose = (prompt > 0.05) & (near[i] > 0.5) & (spatial[i] > 0.5)
    wrong = (outside[i] < 0.05) & (prompt < 0.05)

    # Leave all existing groups intact when the incident support would fail.
    def retain(a):
        return a if len(np.unique(ids[a > 1.0e-10])) >= minimum_pmts() else primary

    variants = {
        "ceiling": envelope,
        "late": primary * (~wrong),
        "halo": background,
        "shared": np.where(spatial[i] < 0.5, background, primary),
        "sparse": np.where(spatial[i] < 0.5, envelope, primary),
        "missing": primary + spare * firm,
        "recover": primary + spare * loose,
        "budget": envelope + spare * firm,
        "arrival": np.where(prompt < 0.05, background, primary) + spare * firm,
        "isolated": primary + room * firm,
        "calibrated": np.where(wrong, 0.0, envelope) + spare * loose,
    }
    # Transfer to/from column 0 is represented by per-digit differences.
    shifts = np.column_stack([retain(a) - primary for a in variants.values()])
    assert np.all(shifts <= room[:, None] + 1.0e-12) and np.all(
        shifts >= -primary[:, None] - 1.0e-12
    )
    return dict(
        modes=list(variants),
        length=L,
        alternative=l2,
        mass=tagged.sum(),
        outside=huge.sum(),
        available=unknown.sum(),
    ), shifts


def apply(F, b, delta):
    G = F.copy()
    G[:, 0] -= delta
    G[:, b] += delta
    assert G.min(initial=0.0) >= -1.0e-10 and np.allclose(G.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
    return G
