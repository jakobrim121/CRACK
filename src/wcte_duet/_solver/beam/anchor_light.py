"""Optical challenge to the identity of the first ring.
Do not require an unchanged beam column after subsequent PE transfers.
Earlier angular hypotheses stay intact unless the fitted incident light
is demonstrably incompatible with the current incoming assignment.
"""

from wcte_duet.settings import minimum_pmts
from ..tracks.departure import evaluate
from ..views.radiance_view import GAIN
import numpy as np


def ownership(ids, q, f):
    # Probability of at least one primary photoelectron per observed PMT.
    # Pulse multiplicities are rounded charge estimates, not truth.
    n = np.maximum(1.0, np.rint(q / GAIN))
    log0 = np.bincount(ids, weights=n * np.log(np.maximum(1.0e-12, 1.0 - f)))
    u = -np.expm1(log0)
    return float(u.sum()), float(np.sqrt(u @ (1.0 - u)))


def proposal(s, Y, F, b, ids, q, beam):
    law, mean, conservative, claimed, lower, upper, assigned = Y.T
    B = F[:, b]
    room = np.maximum(0.0, F[:, 0])
    w = np.minimum(q, 2.0)
    independent = min(s["held"], s["ring"]) > 0.0 and s["sectors"] >= 4
    visible = s["coverage"] >= minimum_pmts() and s["gain"] > np.log(19.0)
    stable = independent and visible and s["consistency"] > 0.95
    if not visible:
        return

    def dice(x, t):
        return float(2.0 * (w @ np.minimum(x, t)) / max(0.001, w @ (x + t)))

    prior = dice(law, B)
    if min(s["agreement"], prior) >= 0.5:
        return
    new = np.clip(mean, 0.0, B + room)
    if len(np.unique(ids[new > 1.0e-10])) < minimum_pmts():
        return
    avail = dice(new, mean)
    old = q @ B / GAIN
    pull = (old - s["charge"]) / np.sqrt(1.0 + 1.2 * s["charge"] + (0.15 * s["charge"]) ** 2)
    short = s["length"] <= 3.0 * 7.9883
    if not short and pull < -2.0 and prior >= 0.25:
        return
    hits, sd = ownership(ids, q, new)
    rem = np.maximum(0.0, B - new)
    hold, s0 = ownership(ids, q, rem)
    before = q @ new / GAIN
    after = q @ rem / GAIN
    sure, ds = ownership(ids, q, np.minimum(new, lower))
    note = dict(
        prior=prior,
        old_agree=s["agreement"],
        old=old,
        charge=s["charge"],
        gain=s["gain"],
        coverage=s["coverage"],
        short=short,
        stable=stable,
        independent=independent,
        choice=s["choice"],
        length=s["length"],
        origin=s["origin"],
        pull=pull,
        available=avail,
        expected=hits,
        err=sd,
        residual=hold,
        sigma=s0,
        lower=sure,
        lower_sd=ds,
        before=before,
        after=after,
        opening=s["opening"],
        need=s["delta"],
        corroborated=s["retained"],
        new_dice=dice(new, B),
    )
    return note, new


def measure(Z, beam, times, F, b, previous):
    if not previous or not b or beam == "muon":
        return
    s, Y = previous
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    pair = proposal(s, Y, F, b, ids, q, beam)
    if pair is None:
        return
    meta, new = pair
    note, mask = evaluate(beam, q, ids, F[:, b], new, s)
    note.update(meta)
    note.update(tag=b, mode="anchor", height=s["coverage"])
    return note, np.column_stack([new, mask]) if mask is not None else new[:, None]
