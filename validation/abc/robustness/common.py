"""Datasets and element sets of the ABC robustness panel (README.md)."""

import os
from pathlib import Path

from sce2g import reference
from sce2g.abc import io

ROOT = Path(os.environ.get("SCE2G_PAPER_DATA", f"/scratch/{os.environ['USER']}/sce2g/sherlock"))
RUN = "Users/sheth/scE2G_temp/scE2G/results/2025_0318_5x_K562_fix_gene_matching"
CRISPR = (
    "Users/sheth/scE2G_temp/scE2G/resources/"
    "EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.tsv.gz"
)
DATASETS = ("K562_Xu", "K562_Wang", "K562_IGVF")
# peak sets called by peaks.py; the paper's MACS2 peaks are read from its run
CALLED = ("macs3", "macs3_p01", "sub50_s1", "sub50_s2", "half_a", "half_b")
SETS = ("paper_macs2", *CALLED, "macs3_n100k", "macs3_n200k")
REFERENCE = "paper_macs2"
# chr22 of K562 Wang, for testing a variant in seconds (smoke.sbatch)
SMOKE = Path(
    os.environ.get("ROBUSTNESS_SMOKE", f"/scratch/{os.environ['USER']}/sce2g/abc_robustness/smoke")
)
# chr21 and chr22 of K562 Wang with the RNA of their genes, for testing the specificity scripts
SMOKE_MULTIOME = SMOKE.with_name("smoke_multiome")
_INPUT = ROOT / "Users/sheth/scE2G_analysis/2025_0127_validation_cell_lines/scE2G_input"
_EC = ROOT / "Users/rosaxma/share/Dulguun/2408_EC_timepoints_2"
# validation cell lines with ATAC and RNA from the same cells: fragments and RNA counts
LINES = {
    "GM12878": (ROOT / "Projects/scE2G/data/10x_GM12878/atac_fragments.tsv.gz",
                ROOT / "Projects/scE2G/data/10x_GM12878/rna_count_matrix.csv.gz"),
    "HCT116": (_INPUT / "HCT116/atac_fragments.tsv.gz", _INPUT / "HCT116/rna_count_matrix.csv.gz"),
    "Jurkat": (_INPUT / "Jurkat/atac_fragments.tsv.gz", _INPUT / "Jurkat/rna_count_matrix.csv.gz"),
    "WTC11_c5": (_INPUT / "WTC11_HPC_lenient/cluster_5/atac_fragments.tsv.gz",
                 _INPUT / "WTC11_HPC_lenient/cluster_5/rna_count_matrix.csv.gz"),
    "WTC11_d0": (_EC / "barcodes/pseudobulk/combinedFrag/Fragments/d0_ipsc_atac.sorted.fragments.bed.gz",
                 _EC / "subset/rna_mtx/d0_ipsc/matrix"),
}  # fmt: skip


def fragments(dataset: str) -> Path:
    """The paper's fragment file of ``dataset``."""
    if dataset == "smoke":
        return SMOKE / "atac_fragments.tsv.gz"
    if dataset == "smoke_multiome":
        return SMOKE_MULTIOME / "atac_fragments.tsv.gz"
    if dataset in LINES:
        return LINES[dataset][0]
    return ROOT / "Projects/scE2G/data/K562_260122" / dataset / "atac_fragments.tsv.gz"


def chrom_sizes(dataset: str) -> dict[str, int]:
    """The reference chromosome sizes (only chr22 for the smoke dataset)."""
    sizes = io.read_chrom_sizes(reference.load().chrom_sizes)
    if dataset == "smoke":
        return {"chr22": sizes["chr22"]}
    if dataset == "smoke_multiome":
        return {c: sizes[c] for c in ("chr21", "chr22")}
    return sizes


def rna(dataset: str) -> Path:
    """The paper's RNA count matrix of ``dataset``."""
    if dataset == "smoke_multiome":
        return SMOKE_MULTIOME / "rna_count_matrix.csv"
    if dataset in LINES:
        return LINES[dataset][1]
    return ROOT / "Projects/scE2G/data/K562_260122" / dataset / "rna_count_matrix.csv.gz"


def peak_file(out: Path, dataset: str, peak_set: str) -> Path:
    """The narrowPeak file of a peak set."""
    if peak_set == "paper_macs2":
        if dataset == "smoke":
            return SMOKE / "paper_macs2.narrowPeak.gz"
        if dataset == "smoke_multiome":
            return SMOKE_MULTIOME / "paper_macs2.narrowPeak.gz"
        return ROOT / RUN / f"{dataset}_pl/Peaks/macs2_peaks.narrowPeak.sorted"
    return out / dataset / "peaks" / f"{peak_set}.narrowPeak.gz"


def peaks_of(element_set: str) -> tuple[str, int]:
    """The peak set of an element set and its number of strongest peaks."""
    if element_set.startswith("macs3_n"):
        return "macs3", int(element_set.removeprefix("macs3_n").removesuffix("k")) * 1000
    return element_set, 150_000
