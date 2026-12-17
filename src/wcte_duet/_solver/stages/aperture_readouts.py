"""Shared entrance vertex tests. Keep the earlier interpretations for comparison."""

from .entrance_readouts import select
from ..tracks.entrance_pair import measure
from ..beam.common_entrance import options

VIEWS = {
    "aperture": "aperture_combine",
    "aperture_pairs": "aperture_both",
    "aperture_counts": "aperture_select",
}


def assemble(base, earlier, test):
    g = base["groups"]
    b = base["beam_column"]
    R = earlier["groups"]
    modes = {}
    if test:
        assert b == earlier["beam_column"] and b
        z, Y = test
        modes = options(g["fractions"], b, R["fractions"], z, Y, g["pmt_ids"], g["charges"])
    result = {}
    for name, key in VIEWS.items():
        if key not in modes:
            result[name] = earlier.copy()
        else:
            G, t, side = modes[key]
            a = "add" if G.shape[1] > g["fractions"].shape[1] else "release"
            result[name] = select(g, b, {key: (G, t, a)}, key)
    return result


def apply_stage(out, sp, times_ns) -> None:
    diag = out["diagnostics"]
    Z = diag["base"]
    original = out["apex"]
    g = original["groups"]
    b = original["beam_column"]
    trial = measure(
        Z, sp, times_ns, g["fractions"], b, diag["entrance_light"], diag["entrance_source"]
    )
    out.update(assemble(original, out["entrance"], trial))
    diag.update(entrance_joint=trial)
