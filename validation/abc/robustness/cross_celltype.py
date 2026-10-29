"""ABC's normalization against K562 in other cell types, on the validation CRISPR data.

python cross_celltype.py OUT CELL_TYPE [THREADS] [split]

CELL_TYPE is HCT116, Jurkat, GM12878 or WTC11: MACS3 peaks on the fragments of its cells, then ABC
with three normalizations of the activity on the same elements: rank matching to K562 (sce2g's
default), quantile matching (abc_pairs.normalize_quantile) and none (RPM). With CELL_TYPE K562 the
three are read from the panel's K562_Wang runs on the paper's peaks (variants abc, qnorm_quantile
and no_qnorm). AUPRC on the cell type's pairs of the validation CRISPR file, scored as the paper's
benchmark (max over the overlapping elements, 0 without), with paired differences from rank
matching. With split (not for K562), the three are also computed on summit_split.py's elements,
with differences from rank matching on the standard elements. Writes
OUT/cross_celltype/CELL_TYPE[.split].tsv.
"""

import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import summit_split
from abc_pairs import normalize_quantile
from common import ROOT, chrom_sizes
from metrics import site_scores

from sce2g import elements, evaluate, reference, train
from sce2g.abc import activity, io, peaks, regions

VALIDATION = (
    "Users/sheth/scE2G_analysis/2025_0129_gene_filtering/intersect_gene_universe/"
    "EPCrisprBenchmark_validation_data_GRCh38.intGENCODEv43.tsv.gz"
)
LINES = ROOT / "Users/sheth/scE2G_analysis/2025_0127_validation_cell_lines"
# fragments and the file of the cell type's barcodes (None: every barcode)
INPUTS = {
    "HCT116": (
        LINES / "HCT116_processing/combined_atac_fragments.tsv.gz",
        LINES / "HCT116_processing/filtered_barcodes_with_clusters.tsv.gz",
    ),
    "Jurkat": (
        LINES / "Jurkat_processing/combined_atac_fragments.tsv.gz",
        LINES / "Jurkat_processing/filtered_barcodes_with_clusters.tsv.gz",
    ),
    "GM12878": (ROOT / "Projects/scE2G/data/10x_GM12878/atac_fragments.tsv.gz", None),
    "WTC11": (
        ROOT / "Users/rosaxma/share/Dulguun/2408_EC_timepoints_2/barcodes/pseudobulk/"
        "combinedFrag/Fragments/d0_ipsc_atac.sorted.fragments.bed.gz",
        None,
    ),
}
NORMALIZATIONS = ("rank", "quantile", "none")
_normalize = activity.normalize


def raw(elements_table, reference_table):
    """`activity.normalize` without a reference: the activity is the RPM."""
    return _normalize(elements_table, None)


def scored(frags, cluster_peaks, name, sizes, threads, candidates=regions.candidates):
    """ABC pairs of expressed genes for each normalization, on the same elements."""
    ref = reference.load()
    genes, tss = io.read_genes(ref.genes), io.read_bed(ref.tss)
    out = {}
    for how, normalize in zip(NORMALIZATIONS, (_normalize, normalize_quantile, raw), strict=True):
        with (
            mock.patch.object(activity, "normalize", normalize),
            mock.patch.object(regions, "candidates", candidates),
        ):
            abc = elements.abc(
                frags, name=name, genes=genes, tss=tss, chrom_sizes=sizes,
                cluster_peaks=cluster_peaks, threads=threads,
            )  # fmt: skip
        out[how] = abc.pred[abc.pred["gene_is_expressed"].astype(bool)]
    return out


def main(out, cell_type, threads="4", split=""):
    out = Path(out)
    crispr = train.read_crispr(ROOT / VALIDATION).rename(columns={"Dataset": "dataset"})
    crispr = crispr[crispr["CellType"] == cell_type]
    genes = io.read_genes(reference.load().tss)
    if cell_type == "K562":
        folders = {"rank": "abc", "quantile": "qnorm_quantile", "none": "no_qnorm"}
        pairs = {}
        for how, folder in folders.items():
            table = pd.read_parquet(out / "K562_Wang/abc" / folder / "paper_macs2.pairs.parquet")
            pairs[how] = table[table["gene_is_expressed"].astype(bool)]
    else:
        path, barcodes = INPUTS[cell_type]
        sizes = chrom_sizes(cell_type)
        frags = elements.read_fragments(path, sizes)
        if barcodes is not None:
            cells = pd.Index(pd.read_csv(barcodes, sep="\t")["cell"])
            frags = frags.take(cells.get_indexer(frags.barcodes)[frags.barcode_codes] >= 0)
        chroms = pd.Categorical.from_codes(frags.chrom_codes, frags.chroms)
        cluster_peaks = peaks.call_fragments(
            chroms, frags.starts, frags.ends, name=cell_type, threads=int(threads)
        )
        pairs = scored(frags, cluster_peaks, cell_type, sizes, int(threads))
        if split:
            cut = scored(
                frags, cluster_peaks, cell_type, sizes, int(threads), summit_split.candidates
            )
            pairs |= {f"{how} split": table for how, table in cut.items()}
    frame = None
    for how, table in pairs.items():
        scores = site_scores(table, crispr, genes, "max")
        frame = scores[["Regulated"]].copy() if frame is None else frame
        frame[how] = scores["abc_score"]
    table = evaluate.benchmark(frame.fillna(0).reset_index(), list(pairs))
    folder = out / "cross_celltype"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{cell_type}.split" if split else cell_type
    table.assign(cell_type=cell_type).to_csv(folder / f"{stem}.tsv", sep="\t", index=False)
    columns = ["score", "pairs", "positives", "AUPRC", "AUPRC_low", "AUPRC_high", "delta_AUPRC",
               "delta_AUPRC_low", "delta_AUPRC_high"]  # fmt: skip
    print(cell_type)
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
