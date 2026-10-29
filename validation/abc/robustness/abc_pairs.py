"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, through `sce2g.elements.abc` as `sce2g run` computes them.
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. A variant branch changes
VARIANT and `run`.

Variant summit_split: each merged region of summit windows is cut halfway between consecutive
summits, so every summit has its own element; TSS windows are added where they overlap no element.
"""

import sys
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import _intervals, activity, io, regions
from sce2g.abc import signal as _signal

VARIANT = "summit_split_no_qnorm"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def candidates(peaks, signal, chrom_sizes, *, exclusion_list, include, n_strongest, extend=250):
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


_normalize = activity.normalize


def raw(elements_table, reference_table):
    """`activity.normalize` without a reference: the activity is the RPM."""
    return _normalize(elements_table, None)


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the summit-split elements of ``peaks``, activity without qnorm."""
    ref = reference.load()
    split = partial(candidates, n_strongest=n_strongest)
    with (
        mock.patch.object(regions, "candidates", split),
        mock.patch.object(activity, "normalize", raw),
    ):
        return elements.abc(
            frags, name=name, genes=io.read_genes(ref.genes), tss=io.read_bed(ref.tss),
            chrom_sizes=chrom_sizes, cluster_peaks=peaks, threads=threads,
        )  # fmt: skip


def main(out, dataset, element_set, threads="4"):
    out = Path(out)
    peak_set, n_strongest = peaks_of(element_set)
    sizes = chrom_sizes(dataset)
    frags = elements.read_fragments(fragments(dataset), sizes)
    peaks = io.read_narrowpeak(peak_file(out, dataset, peak_set))
    abc = run(frags, peaks, n_strongest, name=dataset, chrom_sizes=sizes, threads=int(threads))
    folder = out / dataset / "abc" / VARIANT
    folder.mkdir(parents=True, exist_ok=True)
    abc.enhancers.to_parquet(folder / f"{element_set}.elements.parquet")
    abc.pred[COLUMNS].to_parquet(folder / f"{element_set}.pairs.parquet")
    print(
        f"{dataset} {element_set} {VARIANT}: {len(abc.enhancers)} elements, {len(abc.pred)} pairs"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
