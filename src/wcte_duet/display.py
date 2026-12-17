"""Draw the WCTE mPMT projection used by the LicketyFit event displays."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

from .result import FitResult


@lru_cache(maxsize=1)
def _projection():
    path = Path(__file__).parent / "_solver" / "optics" / "display_data" / "mpmt_projection.csv"
    layout = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)
    slots, x, y, rotations = layout.T
    centers = np.column_stack((x, y))
    channel = np.tile(np.arange(19), len(slots))
    # One central PMT, six on the middle ring, and twelve on the outer ring.
    middle = (channel >= 1) & (channel <= 6)
    outer = channel > 6
    angle = (
        middle * (7 - channel) * (2 * np.pi / 6)
        + outer * (19 - channel) * (2 * np.pi / 12)
        - np.deg2rad(np.repeat(rotations, 19))
    )
    radius = 0.2 * (channel > 0) + 0.2 * outer
    offsets = np.column_stack((radius * np.sin(angle), radius * np.cos(angle)))
    pmts = np.repeat(slots, 19) * 100 + channel
    return slots, centers, pmts, np.repeat(centers, 19, axis=0) + offsets


def _coordinates(pmt_ids):
    """Look up mapped channel IDs on the unfolded detector diagram."""
    _, _, pmts, coordinates = _projection()
    rows = np.searchsorted(pmts, pmt_ids)
    if (rows == len(pmts)).any() or not np.array_equal(pmts[rows], pmt_ids):
        raise ValueError("Use WCTE PMT IDs as 100 * slot + zero-based position")
    return coordinates[rows]


def _draw_modules(axis):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle

    _, centers, _, _ = _projection()
    outlines = [Circle(center, 0.48) for center in centers]
    axis.add_collection(
        PatchCollection(outlines, facecolor="#14263a", edgecolor="#3d5066", linewidth=0.6)
    )
    left, bottom = centers.min(axis=0) - 0.6
    right, top = centers.max(axis=0) + 0.6
    axis.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
    axis.set_axis_off()


def _component_colors(count):
    """The first swatch is always the unassigned light."""
    import matplotlib.pyplot as plt

    palette = ["#44dcc4", "#ffb648", "#af97ff", "#ff7088", "#78c7ff", "#d4eb70"]
    if count > len(palette):
        palette = list(plt.get_cmap("turbo")(np.linspace(0.1, 0.95, count)))
    return ["#8998ab", *palette[:count]]


def plot_event(pmt_ids, values, *, title=None, ring_count=None, axis=None):
    """Draw one PE value or one dominant component label per WCTE PMT.

    Pass a ring count for integer labels, including zero for background.
    Use plot_fit to aggregate repeated pulses before drawing a fitted event.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    from matplotlib.lines import Line2D

    ids = np.asarray(pmt_ids)
    values = np.asarray(values, dtype=float)
    if ids.ndim != 1 or ids.shape != values.shape:
        raise ValueError("PMT IDs and display values must be aligned one-dimensional arrays")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Display values must be finite and nonnegative")
    if ring_count is not None and (
        not isinstance(ring_count, (int, np.integer))
        or ring_count < 0
        or np.any(values > ring_count)
        or np.any(values != np.floor(values))
    ):
        raise ValueError("Supply integer component labels from zero through ring_count")
    points = _coordinates(ids)
    if axis is None:
        figure, axis = plt.subplots(figsize=(7, 5.7), layout="constrained", facecolor="#091828")
    else:
        figure = axis.figure
    _draw_modules(axis)
    axis.set_title(title or "", color="#eff5fc", fontsize=12, weight="normal", pad=9)
    if ring_count is None:
        cmap = plt.get_cmap("inferno").resampled(256)
        # Keep the lowest positive charges visible against an unlit receiver.
        cmap = ListedColormap(cmap(np.linspace(0.37, 1, 256)))
        norm = Normalize(0, max(1.0, float(values.max(initial=0.0))))
    else:
        colors = _component_colors(ring_count)
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(np.arange(ring_count + 2) - 0.5, cmap.N)
    hits = axis.scatter(*points.T, c=values, s=12, cmap=cmap, norm=norm, linewidths=0)

    if ring_count is None:
        bar = figure.colorbar(
            hits, ax=axis, orientation="horizontal", shrink=0.73, pad=0.035, aspect=36
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, colors="#d2dfef", length=2)
        bar.set_label("Charge per PMT (PE)", color="#d2dfef", fontsize=9)
    else:
        names = ["Background"] + [f"Ring {n}" for n in range(1, ring_count + 1)]
        handles = [
            Line2D([], [], color=color, marker="o", markersize=6, linestyle="none", label=name)
            for name, color in zip(names, colors, strict=True)
        ]
        axis.legend(
            handles=handles,
            ncols=min(4, len(names)),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            frameon=False,
            fontsize=9,
            labelcolor="#d2dfef",
            handlelength=0.8,
            columnspacing=1.25,
        )
    return figure, axis


def _sum_by_pmt(ids, charges, fractions):
    """Accumulate PE, including background, before choosing a display color."""
    pmts, rows = np.unique(ids, return_inverse=True)
    measured = np.bincount(rows, weights=charges)
    assigned = np.zeros((len(pmts), fractions.shape[1]))
    np.add.at(assigned, rows, charges[:, None] * fractions)
    return pmts, measured, assigned


def plot_fit(
    result: FitResult,
    *,
    view: Literal["mixed", "hadronic", "resolved", "inclusive"] = "mixed",
    title: str | None = None,
):
    """Compare measured prompt PE with the largest contribution on each tube.

    Colors summarize a fractional assignment. Always use the original shares
    in the fit for charge sums and for overlapping rings.
    """
    import matplotlib.pyplot as plt

    if view not in ("mixed", "hadronic", "resolved", "inclusive"):
        raise ValueError("Choose mixed, hadronic, resolved or inclusive")
    partition = getattr(result, view)
    pmts, measured, assigned = _sum_by_pmt(result.pmt_ids, result.charges_pe, partition.fractions)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.7), layout="constrained", facecolor="#091828")
    if title:
        figure.suptitle(title, color="#eff5fc", fontsize=14, weight="bold")
    plot_event(pmts, measured, axis=axes[0], title="Measured prompt charge")
    plot_event(
        pmts,
        assigned.argmax(axis=1),
        axis=axes[1],
        ring_count=partition.count,
        title=f"Dominant contribution · {view} partition",
    )
    return figure, axes
