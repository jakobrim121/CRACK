"""Analytic WCTE readouts. Pass only measured prompt inputs and the incident species.
A single worker must not execute multiple events concurrently in threads.
"""

import numpy as np


def estimate_column(fit, tag, column=None):
    if not tag:
        return None
    z = fit["fractions"][:, tag].copy() if column is None else np.asarray(column).copy()
    q = fit["charges"]
    return dict(column=int(tag), fraction=z, charge_by_digit=q * z, charge_pe=float(q @ z))
