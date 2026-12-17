"""Seed a primary charged trajectory from the surveyed WCTE beam aperture."""

from dataclasses import dataclass

import numpy as np

from .track_coordinates import Chart


@dataclass(frozen=True)
class Aperture:
    """Physical window in the detector frame, with dimensions in metres."""

    z: float = (-1537.963 + 188.0 + 1.2) / 1000.0
    radius: float = 0.077


class EntranceChart(Chart):
    """Keep the upstream endpoint on the aperture while fitting the path."""

    def __init__(self, model, x, port):
        super().__init__(model, x)
        self.radius = port.radius
        self.initial[2] = port.z
        self.bounds[2] = port.z, port.z

    def full(self, y):
        x, jac, margin, derivative = super().full(y)
        # Divide by the aperture radius so the constraint has metre units.
        radius = self.radius
        aperture = (radius**2 - x[:2] @ x[:2]) / radius
        gradient = -(2.0 / radius) * x[:2] @ jac[:2]
        return x, jac, np.r_[margin, aperture], np.vstack([derivative, gradient])
