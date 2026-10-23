#!/bin/bash
#SBATCH -J sce2g-goldens-hic
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH -o /scratch/%u/sce2g/logs/%x-%j.out
# Legacy scE2G goldens with Hi-C (megamap models, a local .hic in place of the megamap file):
#   sbatch make_goldens_hic.sbatch /path/to/file.hic
set -euo pipefail
HIC=$1
SCE2G=${SCE2G:-$HOME/git/sce2g}
LEGACY=/scratch/$USER/sce2g/legacy-src
OUT=/scratch/$USER/sce2g/golden/b76d206/chr22_hic
export CONDA_PKGS_DIRS=/scratch/$USER/sce2g/conda-pkgs
mkdir -p "$OUT"
sed "s|HIC|$HIC|" "$SCE2G/validation/configs/golden_chr22_hic_clusters.tsv" > "$OUT/clusters.tsv"
sed -e "s|CLUSTERS|$OUT/clusters.tsv|" -e "s|RESULTS|$OUT|g" "$SCE2G/validation/configs/golden_chr22.yaml" > "$OUT/config.yaml"
cd "$LEGACY"
pixi run --manifest-path "$SCE2G/validation/pixi.toml" snakemake -j 4 --use-conda --notemp --configfile "$OUT/config.yaml"
