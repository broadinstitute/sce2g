"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, through `sce2g.elements.abc` as `sce2g run` computes them.
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. A variant branch changes
VARIANT and `run`.

Variant full_peak: the elements are the whole peaks extended by 250 bp, not their summits
± 250 bp (legacy ABC's --ignoreSummits).
"""

import sys
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import _intervals, io, regions
from sce2g.abc import signal as _signal

VARIANT = "full_peak"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def full_peak_candidates(
    peaks, signal, chrom_sizes, *, exclusion_list=None, include=None, n_strongest=150_000,
    extend=250, min_width=500,
):  # fmt: skip
    """`regions.candidates` with whole peaks instead of summits (legacy ABC --ignoreSummits).

    Each kept peak is extended by ``extend`` on both sides, then widened to ``min_width``.
    """
    peaks = regions.prepare_peaks(peaks, chrom_sizes)
    sources = [s if isinstance(s, _signal.Source) else _signal.load(s) for s in signal]
    counts = _signal.mean_count(sources, peaks)
    top = regions.strongest(peaks, counts, n_strongest, chrom_sizes)
    kept = peaks[_intervals.overlaps_any(peaks, top)]
    out = kept[["chr", "start", "end"]].drop_duplicates()  # sub-peaks share their peak's extent
    out = _intervals.slop(out, extend, chrom_sizes)
    short = np.maximum(min_width - (out["end"] - out["start"]).to_numpy(), 0)
    out = _intervals.slop(out, short // 2, chrom_sizes)  # floor on each side, as legacy
    out = _intervals.merge(_intervals.sort(out, chrom_sizes))
    if exclusion_list is not None:
        excluded = regions._as_regions(exclusion_list)
        out = out[~_intervals.overlaps_any(out, excluded)]
    if include is not None:
        extra = regions._as_regions(include)
        extra = extra[_intervals.in_bounds(extra, chrom_sizes)]
        out = pd.concat([out, extra[["chr", "start", "end"]]], ignore_index=True)
    out = _intervals.merge(_intervals.sort(out, chrom_sizes))
    return out.astype({"start": np.int64, "end": np.int64})


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the full-peak elements of ``peaks``."""
    ref = reference.load()
    full_peak = partial(full_peak_candidates, n_strongest=n_strongest)
    with mock.patch.object(regions, "candidates", full_peak):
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
