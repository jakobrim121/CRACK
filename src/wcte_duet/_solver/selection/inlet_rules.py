"""Propagate supported changes to the incident tag between particle views.

The hadronic and mixed fits can have different columns because the latter
keeps electron and positron light. The same index in both matrices need
not refer to the same track.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np

from .bond_rules import options as pair_tests
from .hinge_rules import options as trajectory_tests
from ..beam.port_boundary import region


def choose(hadronic, beam, ids, in_flight, path, paired):
    """Prefer a resolved early turn, then test a possible tag exchange."""
    if path and region(path[0]):
        options = trajectory_tests(path[0], hadronic, beam, path[1], ids, in_flight)
        if options.get("peak_core") is not None:
            return *options["peak_core"], "boundary"
    if paired:
        options = pair_tests(paired[0], hadronic, beam, paired[1], ids, in_flight)
        if options.get("tag_joint") is not None:
            return *options["tag_joint"], "identity"
    return hadronic, beam, None


def mixed(before, old_tag, after, new_tag, mode, inclusive, tag, charge, ids):
    """Match tracks by capped-charge Dice before copying any early split."""
    if mode is None or not old_tag or not tag:
        return inclusive, tag
    weight = np.minimum(charge, 2.0)

    def match(reference):
        rings = inclusive[:, 1:]
        common = weight @ np.minimum(rings, reference[:, None])
        return 2.0 * common / np.maximum(0.001, weight @ rings + weight @ reference)

    if mode == "identity":
        scores = match(before[:, new_tag])
        best = int(np.argmax(scores)) + 1
        if scores[best - 1] > 0.5 and scores[tag - 1] < 0.5:
            return inclusive, best
        return inclusive, tag

    if before.shape != inclusive.shape or match(before[:, old_tag])[tag - 1] < 0.75:
        return inclusive, tag

    # The last hadronic column is the proposed daughter. Transfer the
    # *conditional* split fraction because mixed light can also feed showers.
    incident = before[:, old_tag]
    retained = np.divide(
        incident - after[:, -1], incident, out=np.zeros(len(charge)), where=incident > 1.0e-14
    )
    daughter = inclusive[:, tag] * (1.0 - np.clip(retained, 0.0, 1.0))
    released = np.minimum(inclusive[:, 0], np.maximum(0.0, before[:, 0] - after[:, 0]))
    result = np.column_stack([inclusive, daughter])
    result[:, tag] = np.maximum(0.0, inclusive[:, tag] + released - daughter)
    result[:, 0] = np.maximum(0.0, inclusive[:, 0] - released)
    if any(np.unique(ids[x > 1e-10]).size < minimum_pmts() for x in (result[:, tag], daughter)):
        return inclusive, tag
    assert np.allclose(result.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
    return result, tag
