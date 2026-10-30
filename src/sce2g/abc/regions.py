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
    split_summits: bool = False,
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
    split_summits
        Cut the merged regions halfway between consecutive summits (:func:`split_at_summits`).

    Returns
    -------
    Sorted, merged regions with ``chr``, ``start`` and ``end``; with ``split_summits``, book-ended
    pieces of them.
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
    if split_summits:  # only the summits of regions kept after exclusion cut
        points = pd.DataFrame({"chr": kept["chr"].to_numpy(), "start": summit, "end": summit + 1})
        cutting = _intervals.overlaps_any(points, regions)
    if include is not None:
        extra = _as_regions(include)
        extra = extra[_intervals.in_bounds(extra, chrom_sizes)]
        regions = pd.concat([regions, extra[["chr", "start", "end"]]], ignore_index=True)
    regions = _intervals.merge(_intervals.sort(regions, chrom_sizes))
    if split_summits:
        regions = split_at_summits(
            regions, kept["chr"].to_numpy()[cutting], summit[cutting], chrom_sizes
        )
    return regions.astype({"start": np.int64, "end": np.int64})


def split_at_summits(
    regions: pd.DataFrame,
    chroms: np.ndarray,
    summits: np.ndarray,
    chrom_sizes: Mapping[str, int],
) -> pd.DataFrame:
    """Cut sorted, disjoint regions halfway between consecutive summits inside them.

    Summits are deduplicated; a cut at ``(a + b) // 2`` is kept when it is strictly inside the
    region. Regions with fewer than two summits stay whole.
    """
    points = pd.DataFrame({"chr": chroms, "start": summits, "end": summits + 1})
    points = _intervals.sort(points, chrom_sizes).drop_duplicates(ignore_index=True)
    ip, ir = _intervals.overlap_pairs(points, regions)
    at = points["start"].to_numpy()[ip]
    same = ir[1:] == ir[:-1]
    row, cut = ir[:-1][same], (at[:-1][same] + at[1:][same]) // 2
    inside = cut > regions["start"].to_numpy()[row]
    row, cut = row[inside], cut[inside]
    piece = np.repeat(np.arange(len(regions)), 1 + np.bincount(row, minlength=len(regions)))
    first = np.ones(len(piece), dtype=bool)
    first[1:] = piece[1:] != piece[:-1]
    last = np.ones(len(piece), dtype=bool)
    last[:-1] = first[1:]
    start = regions["start"].to_numpy()[piece]
    end = regions["end"].to_numpy()[piece]
    start[~first] = cut
    end[~last] = cut
    return pd.DataFrame({"chr": regions["chr"].to_numpy()[piece], "start": start, "end": end})


def check_split(split_summits: bool, qnorm_method: str | None) -> None:
    """Refuse rank quantile normalization of summit-split elements."""
    if split_summits and qnorm_method == "rank":
        raise ValueError(
            "split_summits needs qnorm_method='quantile' or no qnorm: rank qnorm matches element "
            "ranks to the reference's (K562: 132,610 non-promoter ranks, extrapolated to 0 near "
            "rank 143,500), and split element sets are larger, so their weakest elements get "
            "activity 0"
        )


def book_ended(regions: pd.DataFrame) -> bool:
    """Whether a region starts where another on its chromosome ends, as summit-split pieces do."""
    start, end = regions["start"].to_numpy(), regions["end"].to_numpy()
    return any(len(np.intersect1d(start[i], end[i])) for _, i in _intervals.by_chrom(regions))


def _as_regions(obj: pd.DataFrame | io.PathLike) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    return io.read_bed(obj)
