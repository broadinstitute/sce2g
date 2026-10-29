#!/bin/bash
#SBATCH -J sherlock-fetch
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 3-00:00:00
#SBATCH -o /scratch/%u/sce2g/logs/%x-%j.out
# Copies the scE2G paper data (README.md) from Sherlock to $DEST, under the same paths
# relative to /oak/stanford/groups/engreitz. Needs an open shared connection (one Duo prompt):
#   ssh -fN -o ControlMaster=yes -o ControlPath=~/.ssh/cm-sherlock -o ControlPersist=12h \
#       <sunetid>@dtn.sherlock.stanford.edu
# Usage: sbatch validation/paper/fetch.sh <group> ...   (groups below)
set -uo pipefail
dest=${DEST:-/scratch/$USER/sce2g/sherlock}
sock=${SOCK:-$HOME/.ssh/cm-sherlock}
host=dtn.sherlock.stanford.edu
data=Projects/scE2G/data
sheth=Users/sheth
scE2G=$sheth/scE2G_temp/scE2G
results=$scE2G/results
analysis=$sheth/scE2G_analysis
crispr=$sheth/CRISPR_comparison_v3/CRISPR_comparison
# run folders without the genome-wide tables
small=(--exclude=encode_e2g_predictions.tsv.gz --exclude=scE2G_predictions.tsv.gz
    --exclude=Pairs.tsv.gz --exclude=Pairs.Kendall.tsv.gz --exclude=atac_matrix.rds
    --exclude=macs2_peaks.narrowPeak --exclude=macs2_peaks.xls --exclude=macs2_summits.bed
    --exclude='*.Counts.bed' --exclude='*.bw')
failed=()

get() {  # get <path> [rsync options]
    local path=$1
    shift
    ssh -S "$sock" -O check $host 2>/dev/null || { echo "connection to Sherlock closed"; exit 1; }
    if [ "$(df --output=avail -BG "$dest" | tail -1 | tr -dc 0-9)" -lt 150 ]; then
        echo "less than 150 GB free in $dest"
        exit 1
    fi
    echo "$(date '+%F %T') $path"
    # some .gz files are plain text, so .gz is compressed too
    rsync -rltR --partial -h --info=stats2 -z --skip-compress=bw/rds/Robj/tbi/bam/zip/png/pdf \
        -e "ssh -S $sock" "$@" "$host:/oak/stanford/groups/engreitz/./$path" "$dest/" \
        || failed+=("$path")
}

# K562 benchmark (PLAN.md 1.1-1.4)
k562() {
    get $data/CRISPR_benchmarking
    get $sheth/sc-E2G/models
    get $sheth/sc-E2G/config
    get $results/2025_0318_5x_K562_fix_gene_matching
    get $data/K562_260122
}

# The scE2G checkout and CRISPR_comparison copy the paper ran from, as they are now (changed
# since the run; its commits are on GitHub)
code() {
    local f
    for f in config models resources ABC ENCODE_rE2G .snakemake/log README.md CLAUDE.md \
        HANDOVER.md TODO.md TESTING.md .gitmodules .gitignore; do
        get $scE2G/$f
    done
    get $scE2G/workflow --exclude=.pixi/
    for f in config resources README.md .gitignore; do
        get $crispr/$f
    done
    get $crispr/workflow --exclude=.snakemake/
}

# Other K562 data (PLAN.md 1.5): megamap, the multiome v3 training run, IGVF Seurat objects
k562_other() {
    get $results/2025_0411_K562_megamap
    get $results/2025_0314_new_retrain_multiome_models
    get $data/10x_McGinnis
}

# Model training and feature analysis runs
training() {
    get $results/2025_0128_retrain_gene_matching
    get $results/2025_0206_new_gene_universe
    get $results/2025_0208_new_feature_analysis
    get $analysis/2024_0626_feature_analysis_for_paper
}

# Validation cell lines; some inputs are in other users' shares
validation() {
    local ec=Users/rosaxma/share/Dulguun/2408_EC_timepoints_2 d
    get $analysis/2025_0127_validation_cell_lines
    get $results/2025_0324_WTC11_EC
    get $results/2025_0324_WTC11_HPC
    get $results/2025_0328_e18_TeloHAEC
    for d in d0_ipsc d1_ps d2_meso d3_ec d4_ec; do
        get $ec/barcodes/pseudobulk/combinedFrag/Fragments/${d}_atac.sorted.fragments.bed.gz
        get $ec/barcodes/pseudobulk/combinedFrag/Fragments/${d}_atac.sorted.fragments.bed.gz.tbi
        get $ec/subset/rna_mtx/$d
    done
    for d in Dataset10/TeloHAEC-CRISPRi Dataset2/teloHAEC-0hr Dataset2/teloHAEC-4hr \
        Dataset2/teloHAEC-24hr; do
        get Users/kaybrand/Share/McGinnis_Data/CharacterizationMcGinnis_$d
    done
}

# Downsampling: inputs, and the runs without their genome-wide tables
downsampling() {
    local r
    get $analysis/2025_0124_new_downsample
    get $analysis/2024_0710_downsample_for_paper
    for r in 1 2 5 10; do
        get $results/2025_0319_downsample_multiome_ratio$r "${small[@]}"
    done
}

# The smaller analyses
analyses() {
    local d
    for d in 2024_0623_CTS_predictions 2024_0823_GWAS_variant_interpretation \
        2024_0909_locus_plots 2025_0115_ENCODE_10x_predictions 2025_0126_new_locus_plots \
        2025_0129_gene_filtering 2025_0211_CRISPR_comparison 2025_0214_new_global_properties \
        2026_0212_enhancers_by_expression archived 2024_0223_stress_testing.tar.gz \
        2024_0524_stress_testing.tar.gz archived.tar.gz IGV_tracks.tar.gz; do
        get $analysis/$d
    done
}

# Other cell types: inputs, the paper's predictions without genome-wide tables, other methods
clusters() {
    local d
    get $results/2025_0318_all_clusters "${small[@]}"
    for d in 10x_GM12878 RNA_matrix/GM12878 10x_PBMC 10x_PBMC_5_supergroups 10x_Islets \
        10x_BMMC_neurips2021 10x_BMMC_neurips2021_5_supergroups Genome_wide_1Mb_prediction_250405; do
        get $data/$d
    done
    get $data/scE2G_250325 --exclude='*.bw'
    get $analysis/2024_0916_global_properties
}

mkdir -p "$dest"
for group in "$@"; do
    $group
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "failed: ${failed[*]}"
    exit 1
fi
echo "$(date '+%F %T') done"
