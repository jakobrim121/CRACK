"""Charge-conserving optical readouts of a fitted event."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .continuity import ArcReview, recover_arc, recover_module
from .resolution import PairReview, assess_pairs, image_groups
from .support import apply, counts_by_column


@dataclass(frozen=True)
class HitShares:
    """Prompt pulses contributing to one ring or the background.

    charges_pe contains only the assigned charge. Indices refer to the
    original input, even if the time selection dropped or reordered hits.
    A shared PMT can appear in several columns with different fractions.
    """

    input_indices: NDArray
    pmt_ids: NDArray
    charges_pe: NDArray
    times_ns: NDArray
    fractions: NDArray


@dataclass(frozen=True)
class Partition:
    """Per-pulse fractions. Column zero is background. Tags are one-based."""

    fractions: NDArray
    beam_column: int = 0

    def __post_init__(self):
        if self.fractions.ndim != 2 or not 0 <= self.beam_column <= self.count:
            raise ValueError("Invalid partition dimensions or beam column")
        if (
            not np.isfinite(self.fractions).all()
            or np.any(self.fractions < -1e-8)
            or not np.allclose(self.fractions.sum(axis=1), 1, rtol=0, atol=1e-8)
        ):
            raise ValueError("Invalid charge fractions")

    @property
    def count(self) -> int:
        return self.fractions.shape[1] - 1

    def pmt_counts(self, pmt_ids: NDArray) -> NDArray:
        """Distinct contributing prompt PMTs, including background at index zero."""
        return counts_by_column(self.fractions, pmt_ids)

    def supported(self, pmt_ids: NDArray, minimum: int | None = None) -> "Partition":
        """Keep supported rings, preserving the association to the original beam."""
        fractions, selection = apply(self.fractions, pmt_ids, minimum)
        if not selection["removed"]:
            return self
        kept = selection["kept"]
        beam = self.beam_column - 1
        tag = 1 + kept.index(beam) if beam in kept else 0
        return Partition(fractions, tag)

    def charge_pe(self, charges_pe: NDArray) -> NDArray:
        """Total PE per column, including unassigned charge at index zero."""
        return charges_pe @ self.fractions


@dataclass(frozen=True)
class OpticalViews:
    """Keep the particle multiplicity and separately identifiable images accessible."""

    mixed: Partition
    resolved: Partition
    sources: tuple[tuple[int, ...], ...]
    arc: ArcReview
    pairs: tuple[PairReview, ...]


def review_optics(
    *,
    ids: NDArray,
    charges_pe: NDArray,
    times_ns: NDArray,
    positions_cm: NDArray,
    early: Partition,
    original: Partition,
    hadronic: Partition,
    joint_shower: bool = False,
    bypass: str = "",
) -> OpticalViews:
    """Review a saved fit using measured inputs in matching prompt-row order.

    The earlier optical grouping supplies an upper bound on recoverable light.
    Set joint_shower only for a fit using the shared-site shower model.
    The original hadronic partition is read only for the overlap veto.
    """
    if bypass:
        sources = tuple((i,) for i in range(1, original.count + 1))
        return OpticalViews(original, original, sources, ArcReview(bypass, np.zeros(len(ids))), ())

    size = len(ids)
    if (
        positions_cm.shape != (size, 3)
        or times_ns.shape != (size,)
        or charges_pe.shape != (size,)
        or any(len(p.fractions) != size for p in (early, original, hadronic))
    ):
        raise ValueError("Optical inputs must be aligned to the prompt rows")
    if len(np.unique(ids)) != size:
        raise ValueError("Expected one prompt entry per PMT")

    arc = recover_arc(
        ids,
        charges_pe,
        times_ns,
        positions_cm,
        early.fractions,
        early.beam_column,
        original.fractions,
        original.beam_column,
    )
    if not arc.applied:
        arc = (
            recover_module(
                ids,
                charges_pe,
                times_ns,
                positions_cm,
                early.fractions,
                early.beam_column,
                original.fractions,
                original.beam_column,
            )
            or arc
        )
    mixed = original
    if arc.applied:
        fractions = original.fractions.copy()
        fractions[:, 0] -= arc.restored
        fractions[:, original.beam_column] += arc.restored
        mixed = Partition(fractions, original.beam_column)

    return resolve(mixed, hadronic, charges_pe, times_ns, joint_shower, arc)


def resolve(mixed, hadronic, charges_pe, times_ns, joint_shower, arc) -> OpticalViews:
    """Rebuild image groups after a change to the optical partition."""
    reviews = assess_pairs(
        mixed.fractions,
        mixed.beam_column,
        hadronic.fractions,
        charges_pe,
        times_ns,
        joint_shower=joint_shower,
    )
    sources = image_groups(mixed.count, reviews)
    resolved = mixed
    if len(sources) < mixed.count:
        # Preserve fractional charge and remap the tag even when earlier
        # columns were combined. Never renormalize or choose a winning hit.
        images = [mixed.fractions[:, 0]]
        tag = 0
        for index, group in enumerate(sources, 1):
            images.append(mixed.fractions[:, group].sum(axis=1))
            if mixed.beam_column in group:
                tag = index
        resolved = Partition(np.column_stack(images), tag)
    return OpticalViews(mixed, resolved, sources, arc, reviews)
