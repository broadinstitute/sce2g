"""Effect of the Hi-C pseudocount distance on chr22 K562 predictions (DNase + H3K27ac + intact Hi-C)."""

import os
import sys
from pathlib import Path

from sce2g import reference
from sce2g.abc import activity, contact, io, predict, regions, score

WORK = Path(os.environ.get("ABC_WORK", f"/scratch/{os.environ['USER']}/abc-model"))
EX = WORK / "legacy-src" / "example_chr" / "chr22"
HIC = sys.argv[1]
THRESHOLD = 0.027

ref = reference.load("hg38")
sizes = io.read_chrom_sizes(ref.chrom_sizes)
signals = activity.load_signals(
    {
        "DHS": [EX / "ENCFF860XAE.chr22.sorted.se.bam"],
        "H3K27ac": [EX / "ENCFF790GFL.chr22.sorted.se.bam"],
    }
)
peaks = io.read_narrowpeak(WORK / "golden/92ac503/main/a_dhs_k27_hic/Peaks/macs2_peaks.narrowPeak")
cand = regions.candidates(
    peaks,
    signals["DHS"],
    sizes,
    exclusion_list=ref.exclusion_list,
    include=EX / "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed",
)
genes = activity.prepare_genes(
    io.read_genes(EX / "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed"), sizes
)
gene_table = activity.genes(genes, signals, sizes, accessibility="DHS")
enh = activity.enhancers(cand, signals, genes, sizes, accessibility="DHS", qnorm=ref.qnorm)
hic = contact.HiC(HIC)
key = ["chr", "start", "end", "TargetGene"]
base = None
for distance in (5_000, 100_000, 1_000_000):
    pred = predict.run(enh, gene_table, accessibility="DHS", hic=hic, pseudocount_distance=distance)
    hits = score.filter_predictions(pred, THRESHOLD)
    pairs = set(map(tuple, hits[key].to_numpy().tolist()))
    base = pairs if base is None else base
    jaccard = len(pairs & base) / len(pairs | base)
    print(f"pseudocount distance {distance:>9,}: {len(pairs):,} predictions, Jaccard {jaccard:.3f}")
