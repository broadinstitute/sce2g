"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS] [VARIANT]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and numerators are sce2g's, through `sce2g.elements.abc` as `sce2g run` computes them.
VARIANT, `denom_top20` (default) or `denom_top50`, divides each numerator by the sum of the 20 or
50 largest numerators of its gene instead of all of them. Writes
OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet.
"""

import sys
from functools import partial
from pathlib import Path
from unittest import mock

from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import io, regions, score

VARIANTS = {"denom_top20": 20, "denom_top50": 50}  # numerators summed in a gene's denominator
VARIANT = "denom_top20"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads, variant=VARIANT):
    """ABC of the fragments with the elements of ``peaks``, scored as ``variant``."""
    ref = reference.load()
    strongest = partial(regions.candidates, n_strongest=n_strongest)
    with mock.patch.object(regions, "candidates", strongest):
        abc = elements.abc(
            frags, name=name, genes=io.read_genes(ref.genes), tss=io.read_bed(ref.tss),
            chrom_sizes=chrom_sizes, cluster_peaks=peaks, threads=threads,
        )  # fmt: skip
    abc.pred["abc_score"] = top_scores(abc.pred, VARIANTS[variant])
    return abc


def top_scores(pred, top):
    """Numerators over the sum of their gene's ``top`` largest; self-promoters 1, 0 if inactive."""
    numerator = pred["abc_numerator"]
    gene = [pred[key] for key in score.GENE_KEYS]
    rank = numerator.groupby(gene).rank(method="first", ascending=False)
    scores = numerator / numerator.where(rank <= top).groupby(gene).transform("sum")
    return scores.mask(pred["is_self_promoter"], (numerator > 0).astype(float))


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
