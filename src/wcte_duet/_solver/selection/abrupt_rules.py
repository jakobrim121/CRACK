"""Conditional hypotheses. Ordinary stops and captures are controls.
Only reconstructed quantities enter these comparisons."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def tests(z, count, sp):
    if not z:
        return {}
    t = np.log(19.0)
    p = z["delta"]
    held = z["held"]
    s = z["strength"]
    observed = s[0] >= minimum_pmts() and z["coverage"] > 0.5 and z["margin"] > 0.0
    inside = z["wall"] > min(z["extra"], 16.0) and z["margin"] > 4.0
    independent = min(z["dark"], z["bright"]) > 0 and z["modules"] >= 4
    firm = observed and p > t and held > 0.0
    stable = firm and independent and z["held2"] > 0.0
    terminal = z["test"] != "bend" and inside
    residual = z["complete_gain"] > t and z["last"] >= 30.0
    clear = stable and (not terminal or residual)
    hard = stable and p > 2 * t
    elastic = z["test"] != "end" and min(s[2:]) >= minimum_pmts()
    multi = count >= 2
    muon = z["null"] == "decay" and z["stop"] < -t
    safe = clear and (not muon or p > 2 * t)
    retained = stable and z["coverage"] > 0.75
    return dict(
        any=firm,
        bright=firm and independent,
        stable=stable,
        clear=clear,
        hard=hard,
        significant=stable and p > 1.645 * z["spread"],
        preferred=stable and z["coverage"] >= z["refcov"],
        end=stable and terminal,
        missing=firm and terminal and residual,
        short=stable and terminal and residual,
        across=stable and terminal and residual and z["wall"] > z["extra"],
        early=firm and z["last"] >= 30.0 and inside and z["complete_gain"] > 0.0,
        interval=firm and z["test"] == "both" and inside and residual,
        scatter=stable and elastic,
        linked=clear and elastic,
        confirmed=clear and elastic and multi,
        separated=stable and elastic and multi and z["angle"] > 7.0,
        multitrack=stable and multi,
        complete=stable and z["test"] == "bend" and elastic,
        strict=hard and elastic and multi,
        robust=hard and (terminal and residual or elastic),
        union=safe and (elastic or terminal and residual),
        conservative=hard and terminal and residual,
        clean=safe and (terminal and residual or elastic and multi),
        resolved=retained and multi,
        combined=(hard and terminal and residual) or (hard and multi and elastic and not muon),
    )
