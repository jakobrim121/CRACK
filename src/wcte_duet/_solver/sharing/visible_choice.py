"""Compare complete measured allocations over perturbed detector module exposures."""

from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import qmc


@lru_cache(maxsize=12)
def weights(n, seed):
    """Unit mass per active module on average, with a Dirichlet draw over the exposure."""
    U = qmc.Sobol(d=n, scramble=True, seed=seed).random_base2(9)
    e = -np.log(np.clip(U, 1.0e-16, 1.0))
    return n * e / e.sum(1)[:, None] - 1.0


def prepare(note, registered, store, detail, before):
    bank = store.get("trials")
    if bank is None:
        return
    entry = detail["early_pulses"].get("search_selected", detail["selected"])
    if not entry.get("used_extension", True):
        bank = bank.original
    if id(bank) not in registered:
        return
    rows, (f, w, reps) = registered[id(bank)]
    packet = store["event"]
    j = next(i for i, p in enumerate(reps) if p is w)
    at = np.searchsorted(packet.input_indices, before["input_indices"])
    np.testing.assert_array_equal(packet.pmt_ids[at], before["pmt_ids"])
    note["_choices"] = (rows, reps, j, at)


def common(x, y, q):
    m = x.shape[1] - 1
    n = y.shape[1] - 1
    if not m or not n:
        return float(m == n)
    a = x[:, 1:]
    b = y[:, 1:]
    E = np.sum(q[:, None, None] * np.minimum(a[:, :, None], b[:, None, :]), axis=0)
    d = 2 * E / np.maximum(1.0e-16, (q @ a)[:, None] + (q @ b)[None, :])
    i, j = linear_sum_assignment(-d)
    return float(d[i, j].sum() / max(m, n))


def judge(log, answer, skip, pulse, method):
    from ..optics.reviews.photon_partition import photon_numbers
    from wcte_duet.support import apply
    from ..optics.reviews.expected_dice import partition
    from ..optics.reviews.observable_electron_turns import consolidate_reported_turns

    item = log.pop("_choices", None)
    log["exposure"] = None
    if item is None or skip:
        return
    rows, reps, j, at = item
    ids = answer["pmt_ids"]
    q = np.minimum(2.0, answer["charges"])
    if not len(q):
        return
    nums = photon_numbers(answer["charges"])
    score = np.array([r["score"] for r in reps])
    valid = np.isfinite(score)
    if not valid[j]:
        return
    field = np.array(
        [
            0.65 * np.asarray(r["charge_by_module"]) + 0.35 * np.asarray(r["joint_by_module"])
            for r in rows
        ]
    )
    valid &= np.isfinite(field).all(1)
    assert valid[j]
    field[~valid] = field[j]
    score[~valid] = -np.inf
    delta = 2.0 * (field - field[j])
    pools = []
    for seed in (89117, 29011):
        trial = score[None, :] + weights(field.shape[1], seed) @ delta.T
        win = np.argmax(trial, axis=1)
        pools.append(np.bincount(win, minlength=len(rows)) / len(win))
    raw = np.array(pools)
    loc = [j] + [int(i) for i in np.flatnonzero(raw.sum(0)) if i != j]
    W = raw[:, loc]
    X = [answer["fractions"]]
    for i in loc[1:]:
        r = consolidate_reported_turns(rows[i])
        ff = r["fractions"]["prompt"][at]
        if not np.isfinite(ff).all() or ff.min() < -1.0e-7:
            X.append(X[0])
            continue
        arr = partition(ff, nums, q, ids) if ff.shape[1] > 1 else np.ones((len(q), 1))
        arr, aux = apply(arr, ids)
        assert np.allclose(arr.sum(1), 1.0, rtol=0.0, atol=1.0e-8) and arr.min() > -1.0e-8
        X.append(arr)
    if not any(x.shape[1] == 2 for x in X):
        return
    n = len(loc)
    Y = np.eye(n)
    for i in range(n):
        for l in range(i):
            Y[l, i] = Y[i, l] = common(X[i], X[l], q)
    sizes = np.array([x.shape[1] - 1 for x in X])

    def choose(w):
        f = w @ Y
        modes = np.bincount(sizes, weights=w)
        mode = int(np.argmax(modes))
        modal = 0 if mode == sizes[0] else int(np.argmax(np.where(sizes == mode, w, -1.0)))
        i = int(np.argmax(f))
        a = int(np.argmax(np.where(sizes == sizes[0], f, -1.0)))
        return dict(modal=modal, expected=i, same=a), f, modes

    h0, _, _ = choose(W[0])
    h1, _, _ = choose(W[1])
    choice, scores, hist = choose(W.mean(0))
    vote = choice["expected"]
    log["exposure"] = dict(
        size=len(X),
        probabilities=hist.tolist(),
        chosen=[int(sizes[c["expected"]]) for c in (h0, h1, choice)],
        score=float(scores[0]),
        proposed=float(scores[vote]),
        alternative=reps[loc[vote]]["family"],
    )
    if sizes[vote] == sizes[h0["expected"]] == sizes[h1["expected"]] == 1:
        return X[vote]
    if method is None or sizes[0] != 2 or pulse["applied"] or "evidence" not in pulse:
        return
    weak = int(pulse["evidence"]["index"])
    A = X[0][:, 1:]
    mass_a = q @ A
    # Align the active sources once for each complete allocation.
    # The assignment uses charge-capped Dice, regardless of the support measure.
    votes = []
    for y in X:
        B = y[:, 1:]
        share = np.minimum(A[:, :, None], B[:, None, :])
        mass = np.sum(q[:, None, None] * share, axis=0)
        D = 2.0 * mass / np.maximum(1.0e-20, mass_a[:, None] + (q @ B)[None, :])
        a, b = linear_sum_assignment(-D)
        f = np.zeros(2)
        if method == "size":
            f[a] = (share > 1.0e-10).sum(0)[a, b]
        else:
            f[a] = mass[a, b] / mass_a[a]
        votes.append(f)
    v = np.einsum("sa,sk->ak", W.T, np.array(votes))
    t = float(pulse["test_probability"])
    score = v.copy()
    if method == "transfer_time":
        score[:, weak] *= t
    limit = 15.0 if method == "size" else 0.5
    ok = bool(np.max(score[:, weak]) < limit and np.min(score[:, 1 - weak]) >= limit)
    k = int(np.argmax(np.where(sizes == 1, scores, -np.inf)))
    log["visibility"] = dict(
        index=weak,
        method=method,
        matched=v.tolist(),
        pulse=t,
        score=score.tolist(),
        proposed=float(scores[k]),
        alternative=reps[loc[k]]["family"],
        accepted=ok,
    )
    if ok:
        log["_visible"] = X[k]
    return
