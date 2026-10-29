"""Summit-split elements: `regions.candidates` with merged regions cut halfway between summits.

As the summit_split variant of abc_pairs.py (branch abc/summit-split): each merged region of
summit windows is cut halfway between consecutive summits, so every summit has its own element;
TSS windows are added where they overlap no element.
"""

import numpy as np
import pandas as pd

from sce2g.abc import _intervals, io, regions
from sce2g.abc import signal as _signal


def candidates(peaks, signal, chrom_sizes, *, exclusion_list, include, n_strongest=150_000,
               extend=250):  # fmt: skip
    """`regions.candidates` with merged regions cut halfway between consecutive summits."""
    peaks = regions.prepare_peaks(peaks, chrom_sizes)
    counts = _signal.mean_count(signal, peaks)
    top = regions.strongest(peaks, counts, n_strongest, chrom_sizes)
    kept = peaks[_intervals.overlaps_any(peaks, top)]
    summit = kept["start"].to_numpy() + kept["summit"].to_numpy()
    points = pd.DataFrame({"chr": kept["chr"].to_numpy(), "start": summit, "end": summit})
    points = _intervals.sort(points, chrom_sizes).drop_duplicates(ignore_index=True)
    windows = _intervals.slop(points, extend, chrom_sizes)
    chrom, at = points["chr"].to_numpy(), points["start"].to_numpy()
    start, end = windows["start"].to_numpy(), windows["end"].to_numpy()
    # consecutive summits whose windows overlap or touch are in one merged region: cut halfway
    same = (chrom[1:] == chrom[:-1]) & (start[1:] <= end[:-1])
    cut = (at[:-1] + at[1:]) // 2
    start = np.where(np.r_[False, same], np.r_[0, cut], start)
    end = np.where(np.r_[same, False], np.r_[cut, 0], end)
    split = pd.DataFrame({"chr": chrom, "start": start, "end": end})
    split = split[~_intervals.overlaps_any(split, io.read_bed(exclusion_list))]
    tss = include[_intervals.in_bounds(include, chrom_sizes)]
    tss = tss.loc[~_intervals.overlaps_any(tss, split), ["chr", "start", "end"]]
    tss = _intervals.merge(_intervals.sort(tss, chrom_sizes))
    out = _intervals.sort(pd.concat([split, tss], ignore_index=True), chrom_sizes)
    return out.astype({"start": np.int64, "end": np.int64})
