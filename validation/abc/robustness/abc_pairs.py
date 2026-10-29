"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, through `sce2g.elements.abc` as `sce2g run` computes them.
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. A variant branch changes
VARIANT and `run`.

Variant top_summit: MACS3 writes one row per summit (--call-summits) and sub-peaks share their
peak's bounds; only the strongest summit of each peak is kept before building the elements.
"""

import sys
from functools import partial
from pathlib import Path
from unittest import mock

from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import io, regions

VARIANT = "top_summit"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def top_summit(peaks):
    """One row per MACS peak: the summit with the highest -log10 p-value (ties: the first)."""
    order = peaks.sort_values("pvalue", ascending=False, kind="stable")
    return order.drop_duplicates(["chr", "start", "end"]).sort_index()


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the elements of the strongest summit of each peak of ``peaks``."""
    peaks = top_summit(peaks)
    ref = reference.load()
    strongest = partial(regions.candidates, n_strongest=n_strongest)
    with mock.patch.object(regions, "candidates", strongest):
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
