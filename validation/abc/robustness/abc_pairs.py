"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, as `sce2g.elements.abc` computes them, but the ATAC RPM of an
element, before quantile normalization, is its peak smoothed cut-site density (`kernel_rpm`).
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. A variant branch changes
VARIANT and `run`.
"""

import sys
from pathlib import Path

import numpy as np
from common import chrom_sizes, fragments, peak_file, peaks_of
from scipy import ndimage

from sce2g import elements, reference
from sce2g.abc import _intervals, activity, io, predict, regions
from sce2g.abc import signal as _signal

VARIANT = "kernel_activity"
BIN, SIGMA = 10, 100  # cut-site bin and Gaussian kernel sigma, in bp
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def kernel_rpm(frags, table):
    """Maximum smoothed cut-site density in each region, per 500 bp and million cut sites.

    Cut sites (both ends of each fragment) are counted in BIN bp bins and smoothed with a
    Gaussian of SIGMA bp truncated at 4 sigma; chrX and chrY are doubled, as read counts are.
    """
    codes = {chrom: i for i, chrom in enumerate(frags.chroms)}
    out = np.zeros(len(table))
    for chrom, idx in _intervals.by_chrom(table):
        rows = frags.chrom_codes == codes.get(chrom, -1)
        cuts = np.concatenate([frags.starts[rows], frags.ends[rows] - 1]) // BIN
        lo = table["start"].to_numpy()[idx] // BIN
        hi = (table["end"].to_numpy()[idx] - 1) // BIN + 1
        counts = np.bincount(cuts, minlength=hi.max()).astype(float)
        density = ndimage.gaussian_filter1d(counts, SIGMA / BIN, truncate=4.0, mode="constant")
        out[idx] = [density[a:b].max() for a, b in zip(lo, hi, strict=True)]
    out *= np.where(_signal.sex_chromosomes(table["chr"]), 2, 1)
    return 1e6 * out * (500 / BIN) / (2 * len(frags))


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the elements of ``peaks``; the element RPM is `kernel_rpm`."""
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
    out = activity.classify(activity.quantify(cand, signals, "element"), gene_table, chrom_sizes)
    out["element_atac_reads_rpm"] = out["element_atac_rpm"]
    out["element_atac_rpm"] = kernel_rpm(frags, out)
    enhancers = activity.add_activity(activity.normalize(out, ref.qnorm), "ATAC")
    pred = predict.run(enhancers, gene_activity, accessibility="ATAC")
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
