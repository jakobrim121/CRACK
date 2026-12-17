"""Qualified conversion physics, including the simpler one-electron control."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from ..conversion_core.pair_model import Model as ReferenceElectron, counted as counted

from ..exact_containment.pair_domes import CompleteEnvelope


class Electron(CompleteEnvelope, ReferenceElectron):
    pass
