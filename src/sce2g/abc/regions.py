"""Candidate enhancer regions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sce2g.abc import _intervals, io
from sce2g.abc import signal as _signal


def prepare_peaks(peaks: pd.DataFrame, chrom_sizes: Mapping[str, int]) -> pd.DataFrame:
    """Keep peaks within the chromosomes of ``chrom_sizes`` and sort them."""
    peaks = peaks[_intervals.in_bounds(peaks, chrom_sizes)]
    return _intervals.sort(peaks, chrom_sizes)


def strongest(
    peaks: pd.DataFrame,
    counts: np.ndarray,
    n: int,
    chrom_sizes: Mapping[str, int],
) -> pd.DataFrame:
    """Merge overlapping peaks, keeping their maximum count, and return the ``n`` strongest.

    Ties are broken by genomic position.
    """
    merged = _intervals.merge(peaks[["chr", "start", "end"]].assign(count=counts), value="count")
    rank = _intervals.chrom_rank(merged["chr"], chrom_sizes)
    order = np.lexsort((merged["start"].to_numpy(), rank, -merged["count"].to_numpy()))
    return merged.iloc[order[:n]].reset_index(drop=True)


def candidates(
    peaks: pd.DataFrame,
    signal: Sequence[_signal.Source | io.PathLike],
    chrom_sizes: Mapping[str, int],
    *,
    exclusion_list: pd.DataFrame | io.PathLike | None = None,
    include: pd.DataFrame | io.PathLike | None = None,
    n_strongest: int = 150_000,
    extend: int = 250,
) -> pd.DataFrame:
    """Candidate elements from peak summits.

    Parameters
    ----------
    peaks
        Peaks, e.g. from :func:`sce2g.abc.peaks.call`. The ``summit`` column is the offset of the
        summit from ``start``; without it, the summit is the peak center.
    signal
        Accessibility files or loaded sources used to rank peaks; counts are averaged.
    chrom_sizes
        Chromosome sizes; also defines the sort order.
    exclusion_list
        Regions to remove.
    include
        Regions always added, typically gene promoters (TSS ± 250 bp).
    n_strongest
        Number of peak clusters kept, ranked by read count.
    extend
        Bases added on each side of a summit.

    Returns
    -------
    Sorted, merged regions with ``chr``, ``start`` and ``end``.
    """
    peaks = prepare_peaks(peaks, chrom_sizes)
    sources = [s if isinstance(s, _signal.Source) else _signal.load(s) for s in signal]
    counts = _signal.mean_count(sources, peaks)
    top = strongest(peaks, counts, n_strongest, chrom_sizes)
    kept = peaks[_intervals.overlaps_any(peaks, top)]
    if "summit" in kept:
        summit = kept["start"].to_numpy() + kept["summit"].to_numpy()
    else:
        summit = (kept["start"].to_numpy() + kept["end"].to_numpy()) // 2
    regions = pd.DataFrame({"chr": kept["chr"].to_numpy(), "start": summit, "end": summit})
    regions = _intervals.slop(regions, extend, chrom_sizes)
    regions = _intervals.merge(_intervals.sort(regions, chrom_sizes))
    if exclusion_list is not None:
        excluded = _as_regions(exclusion_list)
        regions = regions[~_intervals.overlaps_any(regions, excluded)]
    if include is not None:
        extra = _as_regions(include)
        extra = extra[_intervals.in_bounds(extra, chrom_sizes)]
        regions = pd.concat([regions, extra[["chr", "start", "end"]]], ignore_index=True)
    regions = _intervals.merge(_intervals.sort(regions, chrom_sizes))
    return regions.astype({"start": np.int64, "end": np.int64})


def _as_regions(obj: pd.DataFrame | io.PathLike) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    return io.read_bed(obj)
