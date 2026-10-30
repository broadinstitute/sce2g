"""Feature stores of phase 2: predict.cluster with both Kendall nulls, for one contact source.

python phase2_store.py OUT DATASET CONTACT [MEASURE] [THREADS]

DATASET is a K562 dataset of the panel (run on the paper's MACS2 peaks) or a validation cell line
(LINES; MACS3 peaks called on its fragments). CONTACT is powerlaw, megamap (the cache of the
pan-tissue tissues.hic, validation/hic/cache_hic.py) or k562_hic (ENCODE K562 intact Hi-C).
MEASURE is reads or density (kernel activity). Every run computes both Kendall nulls and the
specificity report. Writes OUT/CONTACT[_density]/DATASET/store and its specificity/ tables.
"""

import sys
from pathlib import Path

from common import DATASETS, ROOT, fragments, peak_file, rna

from sce2g import outputs, predict
from sce2g import rna as _rna
from sce2g.abc import contact, io

LINES_ROOT = ROOT / "Users/sheth/scE2G_analysis/2025_0127_validation_cell_lines/scE2G_input"
EC = ROOT / "Users/rosaxma/share/Dulguun/2408_EC_timepoints_2"
LINES = {  # fragments and RNA counts of the validation lines (true multiome)
    "GM12878": (ROOT / "Projects/scE2G/data/10x_GM12878/atac_fragments.tsv.gz",
                ROOT / "Projects/scE2G/data/10x_GM12878/rna_count_matrix.csv.gz"),
    "HCT116": (LINES_ROOT / "HCT116/atac_fragments.tsv.gz", LINES_ROOT / "HCT116/rna_count_matrix.csv.gz"),
    "Jurkat": (LINES_ROOT / "Jurkat/atac_fragments.tsv.gz", LINES_ROOT / "Jurkat/rna_count_matrix.csv.gz"),
    "WTC11_c5": (LINES_ROOT / "WTC11_HPC_lenient/cluster_5/atac_fragments.tsv.gz",
                 LINES_ROOT / "WTC11_HPC_lenient/cluster_5/rna_count_matrix.csv.gz"),
    "WTC11_d0": (EC / "barcodes/pseudobulk/combinedFrag/Fragments/d0_ipsc_atac.sorted.fragments.bed.gz",
                 EC / "subset/rna_mtx/d0_ipsc/matrix"),
}  # fmt: skip
HIC = {
    "megamap": "/scratch/emattei/reference/hic/megamap_tissues_5kb",
    "k562_hic": "/scratch/emattei/abc-model/hic/ENCFF621AIY.hic",
}
MODELS = {"powerlaw": ("multiome_powerlaw_v3", "scATAC_powerlaw_v3"),
          "hic": ("multiome_megamap_v3", "scATAC_megamap_v3")}  # fmt: skip


def main(out, dataset, contact_source, measure="reads", threads="6"):
    variant = contact_source if measure == "reads" else f"{contact_source}_{measure}"
    folder = Path(out) / variant / dataset
    if dataset in DATASETS:
        frags, counts = fragments(dataset), rna(dataset)
        peaks = io.read_narrowpeak(peak_file(Path(out), dataset, "paper_macs2"))
    else:
        (frags, counts), peaks = LINES[dataset], None
    hic = None if contact_source == "powerlaw" else contact.HiC(HIC[contact_source])
    result = predict.cluster(
        frags, rna_counts=_rna.read_counts(counts), name=dataset,
        models=MODELS["powerlaw" if hic is None else "hic"], peaks=peaks, hic=hic,
        kendall_null="both", specificity=True, accessibility_measure=measure,
        store=folder / "store", threads=int(threads),
    )  # fmt: skip
    outputs.write_specificity(result.specificity, folder)
    print(f"{dataset} {variant}: {len(result.cells)} cells; store {folder / 'store'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
