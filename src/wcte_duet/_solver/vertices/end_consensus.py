"""Compare two direct optical estimates at the requested longitudinal tolerance.
The original column and partition are unchanged. Return diagnostic scalars only.
"""


def consensus(length, peak, multiplicity, tolerance=10.0):
    if length is None or peak is None:
        return None
    # Right-censor the change when the first solution lands on the lower grid
    # boundary, or when one interval centred on each estimate cannot overlap.
    boundary = length <= 4.0
    overlap = abs(peak - length) <= 2.0 * tolerance
    central = (length + peak) / 2.0
    if boundary or not overlap:
        return length
    if multiplicity < 2 and central > length:
        return length
    return central
