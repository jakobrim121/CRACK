"""Conservative interpretations of the simultaneous shower and recoil fit.
Restore or demote secondary columns only. Freeze the incident column completely.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np


def tests(z):
    odds = np.log(19.0)
    accepted = (
        z["shared"] >= minimum_pmts()
        and min(z["matched"], z["purity"]) > 0.50
        and z["projected"] >= 7.9883
    )
    track = z["necessity"] > odds and z["held"] > 0.0
    pair = z["evidence"] > odds and z["stable"] > 0.0
    single = z["individual"] > odds and z["initial"] > 0.0
    local = z["own"] > odds and z["local"] > 0.0
    sharp = z["contrast"] > odds and z["edge"] > 0.0
    both = z["onset"] > 0.0 and z["outer"] > 0.0
    regular = 0.8 < z["normal"] < 1.2
    source = (
        z["em_score"] > odds
        and z["individual"] < -odds
        and z["evidence"] < -odds
        and z["own"] < -odds
    )
    secondary = z["em_flight"] > 0.0 and not z["linked"]
    decay = source and secondary and not sharp and not local
    return dict(
        pair=accepted and track and pair,
        alone=accepted and single and track,
        local=accepted and local and pair and track,
        firm=accepted and single and pair and track and local and sharp,
        connected=accepted and single and pair and track and local and z["linked"],
        stable=accepted and single and pair and track and local and sharp and both,
        charged=accepted and single and pair and track and local and sharp and regular,
        complete=accepted and single and pair and track and local and sharp and both and regular,
        onset=accepted
        and single
        and pair
        and track
        and local
        and sharp
        and both
        and z["first"] >= minimum_pmts(),
        shower=source,
        delayed=source and secondary,
        soft=decay,
        clear=decay and z["contrast"] < -odds,
        loss=decay and not accepted,
    )


def apply(F, b, W, cols):
    gone = {j for i, j in cols if j}
    keep = [j for j in range(F.shape[1]) if j not in gone]
    new = [i for i, j in cols if not j]
    A = np.column_stack((F[:, keep], W[:, new]))
    t = keep.index(b)
    if gone:
        A[:, 0] += F[:, sorted(gone)].sum(1)
    if new:
        A[:, 0] -= W[:, new].sum(1)
    assert A.min(initial=0.0) >= -1.0e-8 and np.allclose(A.sum(1), 1.0, atol=1.0e-8, rtol=0.0)
    A[:, 0] = np.maximum(0.0, A[:, 0])
    assert np.array_equal(A[:, t], F[:, b])
    return A, t
