"""Datasets and element sets of the ABC robustness panel (README.md)."""

import os
from pathlib import Path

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


def fragments(dataset: str) -> Path:
    """The paper's fragment file of ``dataset``."""
    return ROOT / "Projects/scE2G/data/K562_260122" / dataset / "atac_fragments.tsv.gz"


def peak_file(out: Path, dataset: str, peak_set: str) -> Path:
    """The narrowPeak file of a peak set."""
    if peak_set == "paper_macs2":
        return ROOT / RUN / f"{dataset}_pl/Peaks/macs2_peaks.narrowPeak.sorted"
    return out / dataset / "peaks" / f"{peak_set}.narrowPeak.gz"


def peaks_of(element_set: str) -> tuple[str, int]:
    """The peak set of an element set and its number of strongest peaks."""
    if element_set.startswith("macs3_n"):
        return "macs3", int(element_set.removeprefix("macs3_n").removesuffix("k")) * 1000
    return element_set, 150_000
