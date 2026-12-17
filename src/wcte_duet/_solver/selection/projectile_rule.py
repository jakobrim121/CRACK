"""Direct leading projectile and energy-compatible electromagnetic competitors.
The 30 MeV cut is used in the optical path prediction. A neutral pion at rest
already needs its rest energy, even before accounting for the photons' momentum.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from .channel_rules import tests
from .recoil_rule import M, P, available
from ..light.photon_residue import MASS


def project(beam, measurement, showers, info, F, b, W):
    if not b or not measurement:
        return {}
    restore = {}
    seen = {s["j"]: s for s in showers} if info else {}
    for z in measurement["rows"]:
        j = z["j"]
        if np.max(W[:, j] - F[:, 0]) > 1.0e-9 or any(
            np.array_equal(W[:, j], v) for v in F[:, 1:].T
        ):
            continue
        trial = tests(z)
        if not trial["firm"]:
            continue
        onset = trial["onset"]
        stable = trial["stable"]
        full = trial["complete"]
        primary = beam == z["material"]
        bright = z["pred"] > z["companion"]
        isolated = z["companion"] < minimum_pmts()
        r = seen.get(j)
        neutral = bool(r and info["score"] > 0.0 and info["min_area"] >= minimum_pmts())
        dominated = neutral and (r["smooth"] > 0.5 or r["major"] > 0.5)
        cut = abs(measurement["shift"]) <= 7.9883
        emission = available(
            measurement["ke"],
            z["opening_KE"],
            np.deg2rad(z["angle"]),
            M[beam],
            M[z["material"]],
            16.0 * P,
        )
        # An elastic-like projectile with no spare pion mass can mimic
        # a conversion. Keep this interpretation as a separate alternative.
        low = emission < MASS
        clean = not dominated
        opts = dict(
            match=primary,
            leading=primary and stable,
            first=primary and onset,
            bounded=primary and full,
            dominant=primary and onset and bright,
            isolated=primary and onset and isolated,
            simple=primary and stable and clean,
            early=primary and onset and clean,
            fixed=primary and full and clean,
            without=primary and onset and not neutral,
            narrow=primary and onset and cut,
            nominal=primary and onset and clean and cut,
            elastic=primary and onset and low,
            light=primary and onset and clean and low,
            recoil=primary and onset and clean and bright,
            proton=beam == "proton" and primary and onset,
            pion=beam == "pion" and primary and onset,
            pion_any=beam == "pion" and onset,
            pion_core=beam == "pion" and primary and onset and clean,
            paired=onset and clean,
            required=onset and bright,
            free=onset and not neutral,
            below=onset and low and clean,
            positive=stable and bright and clean,
            affordable=onset and clean and (not neutral or not low),
            budget=onset and primary and (not neutral or (clean and not low)),
        )
        for label, keep in opts.items():
            if keep:
                restore.setdefault("projectile_" + label, []).append(j)
    return restore
