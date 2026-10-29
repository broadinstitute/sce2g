"""ABC of one element set of the robustness panel, with activity from all fragments.

python abc_pairs.py OUT DATASET ELEMENT_SET [THREADS]

The element set (common.SETS) gives the peaks and the number of strongest peaks; elements,
activity and scores are sce2g's, through `sce2g.elements.abc` as `sce2g run` computes them.
Writes OUT/DATASET/abc/VARIANT/ELEMENT_SET.{elements,pairs}.parquet. A variant branch changes
VARIANT and `run`.

Variant qnorm_quantile: element RPMs are matched to the qnorm reference by quantile, not by rank.
"""

import sys
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from common import chrom_sizes, fragments, peak_file, peaks_of

from sce2g import elements, reference
from sce2g.abc import activity, io, regions

VARIANT = "qnorm_quantile"
COLUMNS = [
    "chr", "start", "end", "element_class", "element_activity", "gene_id", "gene_tss",
    "distance", "contact", "abc_score", "is_self_promoter", "gene_is_expressed",
]  # fmt: skip


def normalize_quantile(enhancers, qnorm):
    """`activity.normalize` of ATAC with the reference's ``dhs_rpm`` at the within-class quantile.

    Linear extrapolation outside the reference's quantiles, clipped at 0, as legacy's
    ``qnorm_method="quantile"``; elements without reads get 0.
    """
    out = enhancers.copy()
    reference_table = pd.read_csv(qnorm, sep="\t")
    is_promoter = (out["element_class"] == "promoter").to_numpy()
    for group, rows in (("promoter", is_promoter), ("nonpromoter", ~is_promoter)):
        ref = reference_table[reference_table["element_class"] == group]
        rpm = out.loc[rows, "element_atac_rpm"]
        quantile = activity._rank(rpm) / rows.sum()
        values = activity._interp_extrapolate(
            ref["quantile"].to_numpy(float), ref["dhs_rpm"].to_numpy(float), quantile
        )
        out.loc[rows, "element_atac_normalized"] = activity._zero_without_signal(
            np.clip(values, 0, None), rpm
        )
    return out


def run(frags, peaks, n_strongest, *, name, chrom_sizes, threads):
    """ABC of the fragments with the elements of ``peaks``, quantile-matched activity."""
    ref = reference.load()
    strongest = partial(regions.candidates, n_strongest=n_strongest)
    with (
        mock.patch.object(regions, "candidates", strongest),
        mock.patch.object(activity, "normalize", normalize_quantile),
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
