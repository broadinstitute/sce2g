#!/bin/bash
# Legacy steps run without Snakemake, for inputs the workflow cannot express.
set -euo pipefail
: "${LEGACY:?}" "${INPUTS:?}" "${OUT:?}" "${PEAKS:?}"
S=$LEGACY/workflow/scripts
REF=$LEGACY/reference
SIZES=$REF/hg38/GRCh38_EBV.no_alt.chrom.sizes.tsv
EX=$LEGACY/example_chr/chr22
TSS=$EX/RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed
GENES=$EX/RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed
GAMMA=1.024238616787792
SCALE=5.9594510043736655

mkdir -p "$OUT/tmp"
SIZES_BED=$OUT/tmp/$(basename "$SIZES").bed
awk 'BEGIN {OFS="\t"} {if (NF > 0) print $1,"0",$2 ; else print $0}' "$SIZES" > "$SIZES_BED"

run() {
  local name=$1 dhs=$2 k27=$3 threshold=$4
  shift 4
  local d=$OUT/$name
  local fmt=threshold${threshold}_self_promoter
  mkdir -p "$d/Peaks" "$d/Neighborhoods" "$d/Predictions" "$d/Metrics"
  cp "$PEAKS" "$d/Peaks/macs2_peaks.narrowPeak.sorted"
  python "$S/makeCandidateRegions.py" \
    --narrowPeak "$d/Peaks/macs2_peaks.narrowPeak.sorted" --accessibility "$dhs" \
    --outDir "$d/Peaks" --chrom_sizes "$SIZES" --chrom_sizes_bed "$SIZES_BED" \
    --regions_blocklist "$REF/hg38/GRCh38_unified_blacklist.bed" --regions_includelist "$TSS" \
    --peakExtendFromSummit 250 --nStrongestPeak 150000
  bedtools intersect -u -a "$GENES" -b "$SIZES_BED" \
    | bedtools sort -faidx "$SIZES" -i stdin | uniq > "$d/processed_genes_file.bed"
  python "$S/run.neighborhoods.py" \
    --candidate_enhancer_regions "$d/Peaks/macs2_peaks.narrowPeak.sorted.candidateRegions.bed" \
    --DHS "$dhs" --default_accessibility_feature DHS --H3K27ac "$k27" \
    --chrom_sizes "$SIZES" --chrom_sizes_bed "$SIZES_BED" --outdir "$d/Neighborhoods" \
    --genes "$d/processed_genes_file.bed" \
    --ubiquitously_expressed_genes "$REF/UbiquitouslyExpressedGenes.txt" \
    --qnorm "$REF/EnhancersQNormRef.K562.txt" "$@"
  python "$S/predict.py" \
    --enhancers "$d/Neighborhoods/EnhancerList.txt" --genes "$d/Neighborhoods/GeneList.txt" \
    --outdir "$d/Predictions" --score_column ABC.Score --chrom_sizes "$SIZES" \
    --accessibility_feature DHS --cellType "$name" --hic_gamma "$GAMMA" --hic_scale "$SCALE" \
    --hic_pseudocount_distance 5000 --score_column powerlaw.Score --scale_hic_using_powerlaw
  python "$S/filter_predictions.py" \
    --output_tsv_file "$d/Predictions/EnhancerPredictionsFull_$fmt.tsv" \
    --output_slim_tsv_file "$d/Predictions/EnhancerPredictions_$fmt.tsv" \
    --output_bed_file "$d/Predictions/EnhancerPredictionsFull_$fmt.bedpe.gz" \
    --output_gene_stats_file "$d/Predictions/GenePredictionStats_$fmt.tsv" \
    --pred_file "$d/Predictions/EnhancerPredictionsAllPutative.tsv.gz" \
    --pred_nonexpressed_file "$d/Predictions/EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz" \
    --score_column ABC.Score --threshold "$threshold" \
    --include_self_promoter True --only_expressed_genes False
  python "$S/grabMetrics.py" \
    --outdir "$d/Metrics" --output_qc_summary "$d/Metrics/QCSummary_$fmt.tsv" \
    --output_qc_plots "$d/Metrics/QCPlots_$fmt.pdf" \
    --macs_peaks "$d/Peaks/macs2_peaks.narrowPeak.sorted.candidateRegions.bed" \
    --neighborhood_outdir "$d/Neighborhoods" \
    --preds_file "$d/Predictions/EnhancerPredictionsFull_$fmt.tsv" \
    --chrom_sizes "$SIZES" --hic_gamma "$GAMMA" --hic_scale "$SCALE"
}

run f_bigwig "$INPUTS/dhs.bw" "$INPUTS/h3k27ac.bw" 0.017
run g_expression "$EX/ENCFF860XAE.chr22.sorted.se.bam" "$EX/ENCFF790GFL.chr22.sorted.se.bam" 0.017 \
  --expression_table "$INPUTS/expression.tsv"
