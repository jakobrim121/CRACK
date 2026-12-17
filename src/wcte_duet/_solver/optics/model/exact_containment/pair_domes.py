"""The coherent conversion source with compact, complete containment."""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from ..conversion_core.electron_parts import legs, core_turn

from .arc import primary, prism
from .domes import certificate
from .models import Envelope, electron_constraints


def arc_with_domes(x):
    water, jac = prism(x)
    dome, dome_jac = certificate(x)
    return np.concatenate((water, dome)), np.concatenate((jac, dome_jac))


class CompleteEnvelope(Envelope):
    def primary_constraints(self, x, particle):
        value, jac = primary(x, particle)
        dome, dome_jac = certificate(x)
        return np.concatenate((value, dome)), np.concatenate((jac, dome_jac))

    def mapped_paths(self, z):
        return self.path_maps(z)

    def secondary_constraints(self, path):
        value, jac = electron_constraints(path, legs, arc_with_domes)
        turn, derivative = core_turn(path)
        return np.r_[value, turn], np.vstack([jac, derivative])
