"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS] [VARIANT]

The element set (common.SETS) gives the peaks; elements, activity and scores are sce2g's, through
`sce2g.elements.abc` as `sce2g run` computes them, but the elements come from every peak group
(`cutoff_all`, the default) or from the groups whose best q-value is at most 0.01 (`cutoff_q01`)
instead of the strongest groups.
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet.
"""

import sys
from functools import partial
from pathlib import Path
from unittest import mock

from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import _intervals, io, regions

VARIANTS = ("cutoff_all", "cutoff_q01")
VARIANT = VARIANTS[0]
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def q01_groups(peaks, counts, n, chrom_sizes):
    """Merged peaks whose best q-value is at most 0.01, in place of ``regions.strongest``."""
    groups = _intervals.merge(peaks[["chr", "start", "end", "qvalue"]], value="qvalue")
    return groups[groups["qvalue"] >= 2]  # -log10 q


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads, variant=VARIANT):
    """ABC of the fragments with the elements of every peak group, or of the q01 groups.

    ``n_strongest`` is not used.
    """
    ref = reference.load()
    every = partial(regions.candidates, n_strongest=len(peaks))  # more than the peak groups
    keep = q01_groups if variant == "cutoff_q01" else regions.strongest
    with (
        mock.patch.object(regions, "candidates", every),
        mock.patch.object(regions, "strongest", keep),
    ):
        return elements.abc(
            frags, name=name, genes=io.read_genes(ref.genes), tss=io.read_bed(ref.tss),
            chrom_sizes=chrom_sizes, cluster_peaks=peaks, threads=threads,
        )  # fmt: skip


def main(out, dataset, element_set, threads="4", variant=VARIANT):
    if variant not in VARIANTS:
        raise SystemExit(f"{variant}: not one of {', '.join(VARIANTS)}")
    out = Path(out)
    peak_set, n_strongest = peaks_of(element_set)
    sizes = chrom_sizes(dataset)
    frags = elements.read_fragments(fragments(dataset), sizes)
    peaks = io.read_narrowpeak(peak_file(out, dataset, peak_set))
    abc = run(
        frags, peaks, n_strongest, name=dataset, chrom_sizes=sizes, threads=int(threads),
        variant=variant,
    )  # fmt: skip
    folder = out / dataset / "abc" / variant
    folder.mkdir(parents=True, exist_ok=True)
    abc.enhancers.to_parquet(folder / f"{element_set}.elements.parquet")
    abc.pred[COLUMNS].to_parquet(folder / f"{element_set}.pairs.parquet")
    print(
        f"{dataset} {element_set} {variant}: {len(abc.enhancers)} elements, {len(abc.pred)} pairs"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
