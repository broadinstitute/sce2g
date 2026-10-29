#!/bin/bash
#SBATCH -J rb-smoke-data
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 0:30:00
#SBATCH -o /scratch/%u/sce2g/logs/%x-%j.out
# chr22 of K562 Wang (fragments and the paper's peaks): the smoke dataset of common.py.
set -euo pipefail
m=${SCE2G_PAPER_DATA:-/scratch/$USER/sce2g/sherlock}
o=${ROBUSTNESS_SMOKE:-/scratch/$USER/sce2g/abc_robustness/smoke}
mkdir -p "$o"
zcat "$m/Projects/scE2G/data/K562_260122/K562_Wang/atac_fragments.tsv.gz" \
    | awk -F'\t' '$1 == "chr22"' | gzip -1 > "$o/atac_fragments.tsv.gz"
awk -F'\t' '$1 == "chr22"' \
    "$m/Users/sheth/scE2G_temp/scE2G/results/2025_0318_5x_K562_fix_gene_matching/K562_Wang_pl/Peaks/macs2_peaks.narrowPeak.sorted" \
    | gzip > "$o/paper_macs2.narrowPeak.gz"
