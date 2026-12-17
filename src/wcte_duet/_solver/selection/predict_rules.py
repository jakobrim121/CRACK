"""Turn supported by two subsets of the surveyed PMT modules."""

from wcte_duet.settings import minimum_pmts
from ..beam.anchor_light import ownership
import numpy as np


def test(v, y, F, b, ids, q, beam):
    B = F[:, b]
    opts = {}
    score = {}
    n = F.shape[1] - 1
    expense = np.log(v["d"])
    clear = np.log(19.0)
    details = []
    for ix, z in enumerate(v["fits"]):
        first = np.clip(y[:, ix], 0.0, B)
        last = B - first
        support = [ownership(ids, q, t) for t in (first, last)]
        vis = min(a for a, d in support)
        secure = min(a - 1.645 * d for a, d in support)
        details.append(dict(vis=vis, secure=secure))
        if (
            vis < minimum_pmts()
            or min(len(np.unique(ids[t > 1.0e-10])) for t in (first, last)) < minimum_pmts()
        ):
            continue
        split = np.column_stack([F, last])
        split[:, b] = first
        beta = 1.0 / (1.344 * np.cos(np.radians(z["opening"])))
        mass = 105.6583755
        star = (139.57039**2 - mass**2) / (2.0 * 139.57039)
        decay = beam == "pion" and z["turn"] <= np.degrees(
            np.arcsin(min(1.0, star * np.sqrt(max(0.0, 1.0 - beta**2)) / (mass * beta)))
        )
        if decay:
            continue
        angle = z["agree"] >= np.sqrt(0.5)
        positive = min(z["block"], z["repeat"], z["other"]) > 0.0
        both = angle and positive
        coherent = z["dist"] <= max(7.9883, v["length"] / v["d"])
        bright = (
            z["pull"] >= -2.0
            and z["high"] <= 2.0
            and z["ambient"] <= 0.2
            and secure >= minimum_pmts()
        )
        valid = z["gain"] > expense and z["pull"] >= -2.0
        significant = z["gain"] > expense + clear
        survive = z["cv"] > expense + clear and z["other"] > clear
        support = z["weak"] >= 0.0
        big = survive and significant and bright and both
        alternative = z["joint"] > expense and z["block"] > 0.0 and angle and bright
        ready = valid and both and survive
        point = z["pitch"] >= 1.0
        decisions = dict(
            positive=both and bright,
            loose=ready,
            point=ready and point,
            near=ready and not point,
            light=ready and bright,
            conditional=both and valid and bright,
            extrapolate=alternative,
            strong=big,
            sharp=big and coherent,
            secure=big and support,
            both=big and coherent and support,
            evidence=both and support and valid,
            consistent=valid and coherent and both,
            one=big and n == 1,
            two=big and n == 2,
            three=big and n == 3,
            high=big and point,
            low=big and not point,
            all=significant and survive,
            block=valid and survive and positive,
            before=ready and n > 1,
            after=ready and n == 1,
            local=both and coherent and bright and survive,
            strict=big and z["weak"] > expense and coherent,
        )
        for name, take in decisions.items():
            if not take:
                continue
            labels = (
                [name, beam + "_" + name]
                if name in ["light", "sharp", "one", "extrapolate", "strong", "two", "before"]
                else [name]
            )
            for label in labels:
                key = "forecast_" + label
                rank = z["gain"] + min(z["cv"], z["held"]) / 2.0
                if rank > score.get(key, -np.inf):
                    score[key] = rank
                    opts[key] = (ix, split, b)
    return details, opts
