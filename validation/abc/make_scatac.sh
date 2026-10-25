#!/bin/bash
# Synthetic scATAC fragments, the legacy fragment-to-tagAlign conversion per group, and legacy runs.
set -euo pipefail
: "${LEGACY:?}" "${OUT:?}"
CPUS=${SLURM_CPUS_PER_TASK:-4}
EX=$LEGACY/example_chr/chr22
mkdir -p "$OUT/inputs"
cd "$OUT/inputs"
python - "$EX/chr22.sorted.tagAlign.gz" <<'PY'
import sys

import numpy as np
import pandas as pd

reads = pd.read_csv(sys.argv[1], sep="\t", header=None, usecols=[0, 1, 2])
rng = np.random.default_rng(7)
length = np.clip(rng.gamma(2.0, 90.0, len(reads)).astype(int), 20, 1500)
barcodes = np.array([f"BC{i:02d}-1" for i in range(7)])
frags = pd.DataFrame(
    {
        "chr": reads[0],
        "start": reads[1],
        "end": reads[1] + length,
        "barcode": rng.choice(barcodes, len(reads)),
        "count": rng.integers(1, 4, len(reads)),
    }
).sort_values(["chr", "start", "end"], kind="stable")
with open("fragments.tsv", "w") as f:
    f.write("# synthetic fragments from the ABC chr22 ATAC example\n")
    frags.to_csv(f, sep="\t", header=False, index=False)
groups = pd.DataFrame({"barcode": barcodes[:6], "group": ["g1", "g1", "g1", "g2", "g2", "g2"]})
groups.to_csv("groups.tsv", sep="\t", index=False)
PY
bgzip -f fragments.tsv && tabix -f -p bed fragments.tsv.gz
for g in g1 g2; do
  awk -v g="$g" 'NR > 1 && $2 == g {print $1}' groups.tsv > "$g.barcodes"
  LC_ALL=C zcat fragments.tsv.gz | sed '/^#/d' | awk 'NR == FNR {keep[$1]; next} ($4 in keep)' "$g.barcodes" - \
    | awk -v OFS='\t' '{mid=int(($2+$3)/2); print $1,$2,mid,"N",1000,"+"; print $1,mid+1,$3,"N",1000,"-"}' \
    | sort -k 1,1V -k 2,2n -k3,3n --parallel "$CPUS" | bgzip -c > "$g.tagAlign.gz"
  tabix -f -p bed "$g.tagAlign.gz"
done
TSS=$EX/RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed
GENES=$EX/RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed
printf 'biosample\tDHS\tATAC\tH3K27ac\tdefault_accessibility_feature\tHiC_file\tHiC_type\tHiC_resolution\talt_TSS\talt_genes\n' > biosamples.tsv
for g in g1 g2; do
  printf '%s\t\t%s\t\tATAC\t\t\t\t%s\t%s\n' "$g" "$PWD/$g.tagAlign.gz" "$TSS" "$GENES" >> biosamples.tsv
done
printf 'biosamplesTable: "%s"\nresults_dir: "%s/legacy/"\n' "$PWD/biosamples.tsv" "$OUT" > config.yaml
(cd "$LEGACY" && snakemake -j "$CPUS" -F --configfile "$OUT/inputs/config.yaml")
