"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS] [VARIANT]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, as `sce2g.elements.abc` computes them, with each element split
into tiles of about 500 bp (variant "tiles").
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. A variant branch changes
VARIANT and `run`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import activity, io, predict, regions
from sce2g.abc import signal as _signal

VARIANT = "tiles"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def tiles(cand, size=500):
    """Each element split into max(1, round(width / size)) contiguous tiles of near-equal width."""
    start = cand["start"].to_numpy()
    width = cand["end"].to_numpy() - start
    n = np.maximum(1, np.round(width / size)).astype(np.int64)
    row = np.repeat(np.arange(len(cand)), n)
    i = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    lo = start[row] + np.round(i * width[row] / n[row]).astype(np.int64)
    hi = start[row] + np.round((i + 1) * width[row] / n[row]).astype(np.int64)
    return pd.DataFrame({"chr": cand["chr"].to_numpy()[row], "start": lo, "end": hi})


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the elements of ``peaks``, split into tiles."""
    ref = reference.load()
    source = _signal._source(f"{name}.tagAlign", frags, "abc")
    cand = regions.candidates(
        peaks, [source], chrom_sizes, exclusion_list=ref.exclusion_list,
        include=io.read_bed(ref.tss), n_strongest=n_strongest,
    )  # fmt: skip
    cand = tiles(cand)
    gene_table = activity.prepare_genes(io.read_genes(ref.genes), chrom_sizes)
    signals = {"ATAC": [source]}
    gene_activity = activity.genes(
        gene_table, signals, chrom_sizes, accessibility="ATAC",
        ubiquitous=io.read_gene_list(ref.ubiquitous_genes),
    )  # fmt: skip
    enhancers = activity.enhancers(
        cand, signals, gene_table, chrom_sizes, accessibility="ATAC", qnorm=ref.qnorm
    )
    pred = predict.run(enhancers, gene_activity, accessibility="ATAC")
    return elements.ABC(peaks, cand, enhancers, gene_activity, pred)


def main(out, dataset, element_set, threads="4", variant=VARIANT):
    if variant != VARIANT:
        raise SystemExit(f"this branch runs variant {VARIANT}, not {variant}")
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
