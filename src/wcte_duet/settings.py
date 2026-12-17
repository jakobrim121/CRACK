"""Ring selection for one fit. Never change a module constant between events."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from numbers import Integral, Real

DEFAULT_MIN_PMTS = 15
# The simulation uses the measured beam spread. The same prior applies to both data and simulation.
DEFAULT_PROTON_BEAM_SIGMA_MRAD = 4.0
_minimum = ContextVar("duet_minimum_pmts", default=DEFAULT_MIN_PMTS)
_angle = ContextVar("duet_track_merge_angle", default=None)


def minimum_pmts() -> int:
    """Required PMT support of a visible track in the current event."""
    return _minimum.get()


def merge_angle(default: float) -> float:
    """Override the relevant stage's nominal turn cut when specified."""
    value = _angle.get()
    return default if value is None else value


@contextmanager
def ring_selection(min_pmts: int, track_merge_angle_deg: float | None):
    """Scope all changes to this call, including exception and early-return paths."""
    if isinstance(min_pmts, bool) or not isinstance(min_pmts, Integral) or min_pmts < 1:
        raise ValueError("min_pmts must be a positive integer")
    angle = track_merge_angle_deg
    if angle is not None:
        if (
            isinstance(angle, bool)
            or not isinstance(angle, Real)
            or not isfinite(angle)
            or not 0 <= angle <= 180
        ):
            raise ValueError("track_merge_angle_deg must be between 0 and 180 degrees")
        angle = float(angle)
    m = _minimum.set(int(min_pmts))
    t = _angle.set(angle)
    try:
        yield
    finally:
        _angle.reset(t)
        _minimum.reset(m)


def proton_spread(value: float | None) -> float:
    """Common transverse beam prior for proton position and momentum fits."""
    if value is None:
        return DEFAULT_PROTON_BEAM_SIGMA_MRAD
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1000:
        raise ValueError("proton_beam_sigma_mrad must be finite and in (0, 1000]")
    return float(value)
