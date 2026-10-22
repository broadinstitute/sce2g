#!/bin/bash
# Genome-wide K562 benchmark: legacy pipeline vs abc-model (DNase + H3K27ac, powerlaw).
set -euo pipefail
: "${LEGACY:?}" "${OUT:?}" "${ABCMODEL:?}"
CPUS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$OUT/data" "$OUT/legacy" "$OUT/new"
cd "$OUT/data"
for f in 2020/11/18/7ed0a13f-5882-4866-a6af-7cee6b1b7d28/ENCFF860XAE.bam 2020/09/30/b1398dda-9f01-434c-b514-a3b4c3142668/ENCFF790GFL.bam; do
  raw=$(basename "$f")
  name=${raw%.bam}.sorted.bam
  [ -s "$raw" ] || [ -s "$name" ] || curl -sS -L -o "$raw" "https://encode-public.s3.amazonaws.com/$f"
  if [ ! -s "$name.bai" ]; then
    pixi run --manifest-path "$ABCMODEL/validation/pixi.toml" samtools sort -@ "$CPUS" -m 2G -T "${TMPDIR:-/tmp}/$raw" -o "$name" "$raw"
    pixi run --manifest-path "$ABCMODEL/validation/pixi.toml" samtools index -@ "$CPUS" "$name"
    rm -f "$raw"
  fi
done
printf 'biosample\tDHS\tATAC\tH3K27ac\tdefault_accessibility_feature\tHiC_file\tHiC_type\tHiC_resolution\talt_TSS\talt_genes\n' > biosamples.tsv
printf 'K562\t%s\t\t%s\tDHS\t\t\t\t\t\n' "$OUT/data/ENCFF860XAE.sorted.bam" "$OUT/data/ENCFF790GFL.sorted.bam" >> biosamples.tsv
printf 'biosamplesTable: "%s"\nresults_dir: "%s/legacy/"\n' "$OUT/data/biosamples.tsv" "$OUT" > legacy.yaml
printf 'biosamplesTable: "%s"\nresults_dir: "%s/new/"\nparams_macs:\n  threads: %s\n' "$OUT/data/biosamples.tsv" "$OUT" "$CPUS" > new.yaml

if [ ! -s "$OUT/legacy/K562/Predictions/EnhancerPredictionsAllPutative.tsv.gz" ]; then
  start=$(date +%s)
  (cd "$LEGACY" && LC_ALL=C pixi run --manifest-path "$ABCMODEL/validation/pixi.toml" \
    snakemake -j "$CPUS" -F --configfile "$OUT/data/legacy.yaml")
  echo "legacy_seconds $(( $(date +%s) - start ))" > "$OUT/legacy_time.txt"
fi
start=$(date +%s)
(cd "$OUT/data" && pixi run --manifest-path "$ABCMODEL/pixi.toml" abc-model run -c new.yaml --force)
echo "new_seconds $(( $(date +%s) - start ))" > "$OUT/new_time.txt"
