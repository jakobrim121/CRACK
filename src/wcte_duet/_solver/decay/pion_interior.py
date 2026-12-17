"""Separate analysis-quality pion light from the faint end of its cone.

A slowing pion emits at progressively smaller angles. The usual 30 MeV
margin ends the analysis segment while the particle can still emit real
photons. Use the existing water-range model to test prompt light on the
inside of that cone. There is no new track search or absolute PE scale.
"""

import numpy as np

from ...settings import minimum_pmts
from ..beam.beam_profile import profile
from ..sharing.incident_exchange import margin
from ..views.ranging_view import optics

C = 29.9792458  # cm/ns
PHASE_INDEX = 1.344
GROUP_INDEX = 1.388


def _projection(positions, extent, table):
    """Expected intensity shape and mean arrival time along the entrance axis."""
    distance, diffusion, opening = table
    # Midpoint quadrature at approximately 1 cm. Include the final part of
    # the path down to Cherenkov threshold, even below the analysis margin.
    steps = max(20, int(np.ceil(extent)))
    ds = extent / steps
    depth = (np.arange(steps)[:, None] + 0.5) * ds
    remaining = extent - depth
    cone = np.interp(remaining, distance, opening)
    radius = np.hypot(positions[:, 0], positions[:, 1])
    dz = positions[:, 2] - depth
    ray = np.maximum(1.0, np.hypot(radius, dz))
    # The angular variance includes correlated transverse displacement and
    # direction changes, as in beam_profile, and the finite receiver aperture.
    u = dz * depth / ray**2
    spread = np.interp(extent, distance, diffusion) - np.interp(remaining, distance, diffusion)
    variance = 0.020**2 + (2.8 / ray) ** 2 + (1 + u + u**2 / 3) * spread
    angle = np.arctan2(radius, dz) - cone
    weight = np.sin(cone) * np.exp(-0.5 * angle**2 / variance)
    weight /= np.sqrt(variance) * (ray**2 + 100.0)
    transit = PHASE_INDEX * np.cos(cone) * ds / C
    arrival = np.cumsum(transit, axis=0) - 0.5 * transit + GROUP_INDEX * ray / C
    light = weight.sum(0)
    return light, (weight * arrival).sum(0) / np.maximum(1.0e-20, light)


def recover(ids, positions, charge, times, beam, prior, mixed, muon, decay_path):
    """Return two disjoint increments taken only from unassigned charge.

    The first must already be supported by two earlier views of the incident
    particle. The second is an inclusive optical estimate for displays.
    Its apparent association with the track cannot establish its ancestry.
    """
    minimum = minimum_pmts()
    if len(ids) < 2 * minimum or len(np.unique(ids)) != len(ids):
        return None
    agreed = np.minimum(prior, mixed)
    total = charge.sum()
    # Reject weak beam tags and substantial competing patterns.
    if total <= 0 or charge @ agreed < 0.75 * total or charge @ beam < 0.5 * total:
        return None
    affinity, length, projected = profile(ids, charge, np.column_stack((1.0 - beam, beam)), "pion")
    if affinity[0] < 0.55 or (decay_path is None and length[0] < 0.65 * projected[0]):
        return None

    table = optics("pion")
    distance, diffusion, opening = table
    tail = margin("pion")
    # profile ends at the analysis margin. The delayed-site model already
    # reports the range down to optical threshold.
    extent = projected[0] + tail if decay_path is None else decay_path
    if not tail < extent < positions[:, 2].max():
        return None
    end = extent - tail
    bend = np.sqrt(
        0.020**2 + np.interp(extent, distance, diffusion) - np.interp(tail, distance, diffusion)
    )
    radius = np.hypot(positions[:, 0], positions[:, 1])
    offset = np.arctan2(radius, positions[:, 2] - end) - np.interp(tail, distance, opening)
    inner = offset < 0.0

    def extended(mask):
        return mask.sum() >= minimum and len(np.unique(ids[mask] // 100)) >= 3

    if not extended(inner) or charge[inner] @ (1.0 - beam[inner]) < 0.25 * charge[inner].sum():
        return None
    light, predicted = _projection(positions, extent, table)
    # Establish the relative scale and clock exclusively on the outer ring.
    outer = ~inner & (beam > 0.5) & (light > 1.0e-4 * light.max())
    if outer.sum() < minimum:
        return None
    residual = times - predicted
    lag = abs(residual - np.median(residual[outer]))
    relative = light / np.median(light[outer]) * np.exp(-0.5 * (lag / 1.65) ** 2)
    # A soft weight with a 5% diffuse floor. This is not a calibrated
    # probability. Reject isolated activity, out-of-time hits and outer arcs.
    weight = relative / (relative + 0.05)
    compatible = (offset < bend) & (lag <= 3.0) & (weight > 0.5)
    if not extended(compatible & inner):
        return None
    supported = compatible & (agreed > 0.5)
    if muon is not None:
        supported &= muon < 0.5
    restored = np.where(supported, np.maximum(0.0, agreed - beam), 0.0)
    if np.count_nonzero(restored > 1.0e-10) < 3:
        restored.fill(0.0)
    extra = np.where(compatible, np.maximum(0.0, weight - beam - restored), 0.0)
    if not np.any(extra + restored):
        return None
    return restored, extra
