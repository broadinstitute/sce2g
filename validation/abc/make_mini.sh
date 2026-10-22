#!/bin/bash
# Small chr22 test inputs (< 512 KB each) and their legacy outputs, for the package tests.
set -euo pipefail
: "${LEGACY:?}" "${OUT:?}"
REGION=${REGION:-chr22:19500000-20500000}
CHR=${REGION%%:*}; RANGE=${REGION#*:}; BEG=${RANGE%-*}; END=${RANGE#*-}
EX=$LEGACY/example_chr/chr22
mkdir -p "$OUT/inputs"
cd "$OUT/inputs"
samtools view -b -s 42.25 -o dhs.bam "$EX/ENCFF860XAE.chr22.sorted.se.bam" "$REGION" && samtools index dhs.bam
samtools view -b -s 42.8 -o h3k27ac.bam "$EX/ENCFF790GFL.chr22.sorted.se.bam" "$REGION" && samtools index h3k27ac.bam
tabix "$EX/chr22.sorted.tagAlign.gz" "$REGION" | awk 'NR % 3 == 0' | bgzip -c > atac.tagAlign.gz
tabix -p bed atac.tagAlign.gz
for f in RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed:genes.bed RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed:tss.bed; do
  awk -v c="$CHR" -v b="$BEG" -v e="$END" 'BEGIN{OFS="\t"} /^#/ {print; next} $1 == c && $2 >= b && $3 <= e' "$EX/${f%%:*}" > "${f##*:}"
done
printf 'biosample\tDHS\tATAC\tH3K27ac\tdefault_accessibility_feature\tHiC_file\tHiC_type\tHiC_resolution\talt_TSS\talt_genes\n' > biosamples.tsv
printf 'mini_dhs\t%s\t\t%s\tDHS\t\t\t\t%s\t%s\n' "$PWD/dhs.bam" "$PWD/h3k27ac.bam" "$PWD/tss.bed" "$PWD/genes.bed" >> biosamples.tsv
printf 'mini_atac\t\t%s\t\tATAC\t\t\t\t%s\t%s\n' "$PWD/atac.tagAlign.gz" "$PWD/tss.bed" "$PWD/genes.bed" >> biosamples.tsv
printf 'biosamplesTable: "%s"\nresults_dir: "%s/legacy/"\n' "$PWD/biosamples.tsv" "$OUT" > config.yaml
(cd "$LEGACY" && snakemake -j 4 -F --configfile "$OUT/inputs/config.yaml")
# Mini fragments for the single-cell tests (run after make_scatac.sh).
if [ -n "${SCATAC:-}" ]; then
  (zcat "$SCATAC/fragments.tsv.gz" | head -1; tabix "$SCATAC/fragments.tsv.gz" "$REGION" | awk 'NR % 5 == 0') \
    | gzip -n -9 > "$OUT/inputs/fragments.tsv.gz"
  cp "$SCATAC/groups.tsv" "$OUT/inputs/groups.tsv"
fi
