"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS] [VARIANT]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, through `sce2g.elements.abc` as `sce2g run` computes them.
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. VARIANT (default abc) names
sce2g's ABC options (OPTIONS); the *_sce2g variants port the prototypes of the same name.
"""

import sys
from functools import partial
from pathlib import Path
from unittest import mock

from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import io, regions

OPTIONS = {
    "abc": {},
    "kernel_activity_sce2g": {"accessibility_measure": "density"},
    "summit_split_no_qnorm_sce2g": {"split_summits": True, "qnorm_method": None},
    "summit_split_quantile_sce2g": {"split_summits": True, "qnorm_method": "quantile"},
    "summit_split_kernel_sce2g": {
        "split_summits": True, "qnorm_method": "quantile", "accessibility_measure": "density"
    },
}  # fmt: skip
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads, **options):
    """ABC of the fragments with the elements of ``peaks``, with sce2g's ABC ``options``."""
    ref = reference.load()
    strongest = partial(regions.candidates, n_strongest=n_strongest)
    with mock.patch.object(regions, "candidates", strongest):
        return elements.abc(
            frags, name=name, genes=io.read_genes(ref.genes), tss=io.read_bed(ref.tss),
            chrom_sizes=chrom_sizes, cluster_peaks=peaks, threads=threads, **options,
        )  # fmt: skip


def main(out, dataset, element_set, threads="4", variant="abc"):
    out = Path(out)
    peak_set, n_strongest = peaks_of(element_set)
    sizes = chrom_sizes(dataset)
    frags = elements.read_fragments(fragments(dataset), sizes)
    peaks = io.read_narrowpeak(peak_file(out, dataset, peak_set))
    abc = run(
        frags, peaks, n_strongest, name=dataset, chrom_sizes=sizes, threads=int(threads),
        **OPTIONS[variant],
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
