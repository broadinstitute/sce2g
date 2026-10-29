"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, as `sce2g.elements.abc` computes them, but without quantile
normalization: the activity of an element is its ATAC RPM.
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. A variant branch changes
VARIANT and `run`.
"""

import sys
from pathlib import Path

from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, features, reference
from sce2g.abc import activity, io, predict, regions
from sce2g.abc import signal as _signal

VARIANT = "no_qnorm"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the elements of ``peaks``; activity is the ATAC RPM."""
    ref = reference.load()
    source = _signal._source(f"{name}.tagAlign", frags, "abc")
    cand = regions.candidates(
        peaks, [source], chrom_sizes, exclusion_list=ref.exclusion_list,
        include=io.read_bed(ref.tss), n_strongest=n_strongest,
    )  # fmt: skip
    gene_table = activity.prepare_genes(io.read_genes(ref.genes), chrom_sizes)
    signals = {"ATAC": [source]}
    gene_activity = activity.genes(
        gene_table, signals, chrom_sizes, accessibility="ATAC",
        ubiquitous=io.read_gene_list(ref.ubiquitous_genes),
    )  # fmt: skip
    enhancers = activity.enhancers(
        cand, signals, gene_table, chrom_sizes, accessibility="ATAC", qnorm=None
    )
    pred = predict.run(enhancers, gene_activity, accessibility="ATAC")
    pred["is_self_genic"] = features.self_genic(pred, gene_table)
    return elements.ABC(peaks, cand, enhancers, gene_activity, pred)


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
