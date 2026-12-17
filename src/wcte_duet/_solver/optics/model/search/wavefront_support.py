"""Preserve independently measured wavefronts during count changes."""

import numpy as np


def section_mapping(model, state, proposal):
    """Recover the counted columns of a serial trajectory from its cores."""
    from ..charged_chain.chain_model import counted_groups

    cores = state["posterior"][1:].T
    groups = counted_groups(model, state)
    if len(groups) != proposal.shape[1] - 1 or not all(
        np.allclose(cores[:, group].sum(1), proposal[:, j + 1], atol=2e-14, rtol=0)
        for j, group in enumerate(groups)
    ):
        return None
    return groups
