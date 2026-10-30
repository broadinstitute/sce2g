"""Feature stores of phase 2: predict.cluster with both Kendall nulls, for one contact source.

python phase2_store.py OUT DATASET CONTACT [OPTIONS] [THREADS]

DATASET is a K562 dataset of the panel (run on the paper's MACS2 peaks) or a validation cell line
(common.LINES; MACS3 peaks called on its fragments). CONTACT is powerlaw, megamap (the cache of the
pan-tissue tissues.hic, validation/hic/cache_hic.py) or k562_hic (ENCODE K562 intact Hi-C).
OPTIONS are sce2g's ABC options (ABC_OPTIONS): reads (the default elements and activity), density
(kernel activity), split (summit-split elements, activity as RPM) or splitq (summit-split
elements, quantile qnorm). Every run computes both Kendall
nulls; the power-law runs with read counts also write the specificity report. Writes
OUT/CONTACT[_OPTIONS]/DATASET/store and its specificity/ tables.
"""

import sys
from pathlib import Path

from common import DATASETS, fragments, peak_file, rna

from sce2g import outputs, predict
from sce2g import rna as _rna
from sce2g.abc import contact, io

HIC = {
    "megamap": "/scratch/emattei/reference/hic/megamap_tissues_5kb",
    "k562_hic": "/scratch/emattei/abc-model/hic/ENCFF621AIY.hic",
}
ABC_OPTIONS = {
    "reads": {},
    "density": {"accessibility_measure": "density"},
    "split": {"split_summits": True, "qnorm_method": None},
    "splitq": {"split_summits": True, "qnorm_method": "quantile"},
}
MODELS = {"powerlaw": ("multiome_powerlaw_v3", "scATAC_powerlaw_v3"),
          "hic": ("multiome_megamap_v3", "scATAC_megamap_v3")}  # fmt: skip


def main(out, dataset, contact_source, options="reads", threads="6"):
    variant = contact_source if options == "reads" else f"{contact_source}_{options}"
    folder = Path(out) / variant / dataset
    peaks = None  # validation lines: MACS3 peaks called by predict.cluster
    if dataset in DATASETS:
        peaks = io.read_narrowpeak(peak_file(Path(out), dataset, "paper_macs2"))
    hic = None if contact_source == "powerlaw" else contact.HiC(HIC[contact_source])
    report = contact_source == "powerlaw" and options == "reads"
    result = predict.cluster(
        fragments(dataset), rna_counts=_rna.read_counts(rna(dataset)), name=dataset,
        models=MODELS["powerlaw" if hic is None else "hic"], peaks=peaks, hic=hic,
        kendall_null="both", specificity=report, store=folder / "store", threads=int(threads),
        **ABC_OPTIONS[options],
    )  # fmt: skip
    outputs.write_specificity(result.specificity, folder)
    print(f"{dataset} {variant}: {len(result.cells)} cells; store {folder / 'store'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
