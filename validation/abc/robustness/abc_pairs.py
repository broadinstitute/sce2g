"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS] [VARIANT]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements are
sce2g's, as `sce2g.elements.abc` computes them. Variant `signal_denominator`: the numerator is
the element RPM times the powerlaw contact, and the denominator of a gene sums the same over
all reads within 5 Mb of its TSS, in elements or not. Writes
OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet.
"""

import sys
from pathlib import Path

import numpy as np
from common import chrom_sizes, fragments, peak_file, peaks_of
from scipy.signal import fftconvolve

from sce2g import elements, reference
from sce2g.abc import activity, contact, io, predict, regions
from sce2g.abc import signal as _signal

VARIANT = "signal_denominator"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip
BIN = 100  # bp
WINDOW = 5_000_000  # as predict.run


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the elements of ``peaks``, over the contact of all reads."""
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
    enhancers = activity.enhancers(cand, signals, gene_table, chrom_sizes, accessibility="ATAC")
    pred = predict.run(enhancers, gene_activity, accessibility="ATAC")
    numerator = pred["abc_numerator"].to_numpy()
    score = numerator / denominator(frags, pred, chrom_sizes, source.total)
    self_promoter = pred["is_self_promoter"].to_numpy(bool)
    score[self_promoter] = np.where(numerator[self_promoter] > 0, 1.0, 0.0)
    pred["abc_score"] = score
    return elements.ABC(peaks, cand, enhancers, gene_activity, pred)


def denominator(frags, pred, chrom_sizes, total):
    """Per pair, the RPM times the powerlaw contact with the TSS of all reads within 5 Mb."""
    n = WINDOW // BIN
    distance = np.abs(np.arange(-n, n + 1)) * BIN
    kernel = contact.powerlaw(distance, contact.DEFAULT_GAMMA, contact.DEFAULT_SCALE)
    codes = {chrom: i for i, chrom in enumerate(frags.chroms)}
    out = np.full(len(pred), np.nan)
    for chrom, rows in pred.groupby("chr").indices.items():
        on = frags.chrom_codes == codes.get(chrom, -1)
        s, e = frags.starts[on].astype(np.int64), frags.ends[on].astype(np.int64)
        mid = s + (e - s) // 2  # reads [s, mid) and [mid + 1, e)
        twice = np.concatenate([s + mid, mid + 1 + e])  # twice the read midpoints
        counts = np.bincount(twice // (2 * BIN), minlength=chrom_sizes[chrom] // BIN + 1)
        if chrom.endswith(("X", "Y")):  # doubled, as the element reads
            counts = 2 * counts
        signal = fftconvolve(counts.astype(float), kernel, mode="same")
        out[rows] = 1e6 / total * signal[pred["gene_tss"].to_numpy()[rows] // BIN]
    return out


def main(out, dataset, element_set, threads="4", variant=VARIANT):
    if variant != VARIANT:
        raise ValueError(f"this branch has only the {VARIANT} variant, not {variant}")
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
