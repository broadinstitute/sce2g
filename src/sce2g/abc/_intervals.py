"""Interval operations on genomic coordinate tables.

Intervals are half-open ``[start, end)``. Tables have ``chr``, ``start`` and ``end`` columns.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np
import pandas as pd


def chrom_rank(chroms: pd.Series, chrom_sizes: Mapping[str, int]) -> np.ndarray:
    """Index of each chromosome in ``chrom_sizes`` order, -1 when absent."""
    order = {c: i for i, c in enumerate(chrom_sizes)}
    return chroms.map(order).fillna(-1).to_numpy(np.int64)


def by_chrom(df: pd.DataFrame) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(chrom, row positions)`` in order of first appearance."""
    yield from df.groupby("chr", sort=False).indices.items()


def sort(df: pd.DataFrame, chrom_sizes: Mapping[str, int]) -> pd.DataFrame:
    """Sort by chromosome-sizes order, then start, keeping the input order of ties."""
    rank = chrom_rank(df["chr"], chrom_sizes)
    if (rank < 0).any():
        missing = df.loc[rank < 0, "chr"].iloc[0]
        raise ValueError(f"chromosome {missing!r} is not in the chromosome sizes")
    order = np.lexsort((df["start"].to_numpy(), rank))
    return df.iloc[order].reset_index(drop=True)


def in_bounds(df: pd.DataFrame, chrom_sizes: Mapping[str, int]) -> np.ndarray:
    """Rows overlapping ``[0, size)`` of a chromosome in ``chrom_sizes``."""
    size = df["chr"].map(chrom_sizes).to_numpy(np.float64)
    start, end = _padded(df["start"].to_numpy(), df["end"].to_numpy())
    return ~np.isnan(size) & (start < size) & (end > 0)


def slop(df: pd.DataFrame, width: int, chrom_sizes: Mapping[str, int]) -> pd.DataFrame:
    """Extend intervals by ``width`` on both sides, clipped to the chromosome."""
    size = df["chr"].map(chrom_sizes).to_numpy(np.int64)
    out = df.copy()
    out["start"] = np.maximum(df["start"].to_numpy() - width, 0)
    out["end"] = np.minimum(df["end"].to_numpy() + width, size)
    return out


def merge(df: pd.DataFrame, value: str | None = None) -> pd.DataFrame:
    """Merge overlapping and book-ended intervals of a sorted table.

    With ``value``, the merged rows keep the maximum of that column.
    """
    chroms = df["chr"].to_numpy()
    starts = df["start"].to_numpy()
    ends = df["end"].to_numpy()
    if len(df) == 0:
        cols = ["chr", "start", "end"] + ([value] if value else [])
        return pd.DataFrame(columns=cols)
    running_end = _running_max_by_chrom(chroms, ends)
    new = np.ones(len(df), dtype=bool)
    new[1:] = (chroms[1:] != chroms[:-1]) | (starts[1:] > running_end[:-1])
    group = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(df)] - 1
    out = pd.DataFrame({"chr": chroms[first], "start": starts[first], "end": running_end[last]})
    if value is not None:
        out[value] = df[value].groupby(group).max().to_numpy()
    return out


def overlaps_any(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """Rows of ``a`` overlapping at least one interval of ``b``."""
    hit = np.zeros(len(a), dtype=bool)
    b_groups = dict(by_chrom(b))
    a_start, a_end = _padded(a["start"].to_numpy(), a["end"].to_numpy())
    b_start, b_end = _padded(b["start"].to_numpy(), b["end"].to_numpy())
    for chrom, ia in by_chrom(a):
        ib = b_groups.get(chrom)
        if ib is not None:
            n = count_overlaps(np.sort(b_start[ib]), np.sort(b_end[ib]), a_start[ia], a_end[ia])
            hit[ia] = n > 0
    return hit


def overlap_pairs(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row positions ``(ia, ib)`` of all overlapping pairs, ordered by ``a`` then ``b`` start."""
    b_groups = dict(by_chrom(b))
    out_a, out_b = [], []
    a_start_all, a_end_all = _padded(a["start"].to_numpy(), a["end"].to_numpy())
    b_start_all, b_end_all = _padded(b["start"].to_numpy(), b["end"].to_numpy())
    for chrom, ia in by_chrom(a):
        ib = b_groups.get(chrom)
        if ib is None:
            continue
        order = np.argsort(b_start_all[ib], kind="stable")
        ib = ib[order]
        bs, be = b_start_all[ib], b_end_all[ib]
        a_s, a_e = a_start_all[ia], a_end_all[ia]
        longest = (be - bs).max()
        lo = np.searchsorted(bs, a_s - longest, side="right")
        hi = np.searchsorted(bs, a_e, side="left")
        n = np.maximum(hi - lo, 0)
        rows = np.repeat(np.arange(len(ia)), n)
        offsets = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        cand = lo[rows] + offsets
        keep = be[cand] > a_s[rows]
        out_a.append(ia[rows[keep]])
        out_b.append(ib[cand[keep]])
    if not out_a:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(out_a), np.concatenate(out_b)


def count_overlaps(
    read_starts: np.ndarray,
    read_ends: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Number of reads overlapping each region; read arrays must be sorted."""
    starts, ends = like(starts, read_ends), like(ends, read_starts)
    return np.searchsorted(read_starts, ends, side="left") - np.searchsorted(
        read_ends, starts, side="right"
    )


def like(values: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """``values`` clipped to the integer type of ``positions``, so searchsorted does not copy them."""
    if not (np.issubdtype(values.dtype, np.integer) and np.issubdtype(positions.dtype, np.integer)):
        return values
    info = np.iinfo(positions.dtype)
    return np.clip(values, info.min, info.max).astype(positions.dtype, copy=False)


def _padded(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Treat zero-length intervals as 1 bp on each side, as bedtools does."""
    empty = starts == ends
    if not empty.any():
        return starts, ends
    return np.where(empty, starts - 1, starts), np.where(empty, ends + 1, ends)


def _running_max_by_chrom(chroms: np.ndarray, ends: np.ndarray) -> np.ndarray:
    out = np.empty_like(ends)
    boundaries = np.flatnonzero(chroms[1:] != chroms[:-1]) + 1
    for lo, hi in zip(np.r_[0, boundaries], np.r_[boundaries, len(ends)], strict=True):
        out[lo:hi] = np.maximum.accumulate(ends[lo:hi])
    return out
