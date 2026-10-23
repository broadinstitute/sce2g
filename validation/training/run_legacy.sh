#!/bin/bash
# Legacy ENCODE_rE2G training on one legacy scE2G cluster:
#   run_legacy.sh <cluster results dir> <model dir> <out dir>
# Runs overlap_features_with_crispr_data.R, process_crispr_data.R and train_model.py in the
# legacy encode_re2g conda env (sklearn 1.2.1).
set -euo pipefail
cluster=$(realpath "$1") model=$(realpath "$2") out=$(realpath -m "$3")
here=$(cd "$(dirname "$0")" && pwd)
legacy=${SCE2G_LEGACY:-/scratch/$USER/sce2g/legacy-src}
env=$(grep -l "^name: encode_re2g" "$legacy"/.snakemake/conda/*.yaml | head -1)
env=${env%.yaml}
scripts=$legacy/ENCODE_rE2G/workflow/scripts
mkdir -p "$out/model"
"$env/bin/Rscript" "$here/snakemake_mock.R" "$scripts/feature_tables/overlap_features_with_crispr_data.R" \
  input.features="$cluster/genomewide_features.tsv.gz" \
  input.crispr="$legacy/resources/EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.tsv.gz" \
  input.feature_table_file="$model/feature_table.tsv" \
  input.tss="$legacy/resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.TSS500bp.bed" \
  params.tpm_threshold=0 wildcards.nafill=NAfilled \
  output.features="$out/crispr_features.tsv.gz" output.missing="$out/crispr_missing.tsv.gz"
"$env/bin/Rscript" "$here/snakemake_mock.R" "$scripts/feature_tables/process_crispr_data.R" \
  input.crispr_features="$out/crispr_features.tsv.gz" \
  params.genes="$legacy/resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.TSS500bp.bed" \
  output.processed="$out/for_training.tsv.gz"
"$env/bin/python" "$scripts/model_training/get_params.py" \
  --default_params "{'solver': 'lbfgs', 'fit_intercept': True, 'penalty': None, 'max_iter': '1e8', 'class_weight': None, 'tol': '1e-4', 'warm_start': False, 'random_state': 0, 'verbose': True, 'n_jobs': 1}" \
  --override_params "NaN" --output_file "$out/model/training_params.pkl"
cd "$scripts/model_training"
"$env/bin/python" train_model.py --crispr_features_file "$out/for_training.tsv.gz" \
  --feature_table_file "$model/feature_table.tsv" --out_dir "$out/model" \
  --polynomial False --epsilon 0.01 --params_file "$out/model/training_params.pkl"
