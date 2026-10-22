#!/bin/bash
# Derived inputs for golden runs: DHS replicates, bigWigs, expression table.
set -euo pipefail
: "${LEGACY:?}" "${INPUTS:?}"
EX=$LEGACY/example_chr/chr22
mkdir -p "$INPUTS"
cd "$INPUTS"

for seed in 1 2; do
  samtools view -b -s "$seed.5" -o "dhs_rep$seed.bam" "$EX/ENCFF860XAE.chr22.sorted.se.bam"
  samtools index "dhs_rep$seed.bam"
done

awk '$1 == "chr22"' "$LEGACY/reference/hg38/GRCh38_EBV.no_alt.chrom.sizes.tsv" > chr22.sizes
for pair in ENCFF860XAE:dhs ENCFF790GFL:h3k27ac; do
  acc=${pair%%:*}
  name=${pair##*:}
  bedtools genomecov -ibam "$EX/$acc.chr22.sorted.se.bam" -bg -scale 0.37 \
    | LC_ALL=C sort -k1,1 -k2,2n > "$name.bedGraph"
  bedGraphToBigWig "$name.bedGraph" chr22.sizes "$name.bw"
  rm "$name.bedGraph"
done

python - "$EX/RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed" expression.tsv <<'PY'
import sys

import numpy as np
import pandas as pd

genes = pd.read_table(sys.argv[1], header=None, comment="#")[3].drop_duplicates()
rng = np.random.default_rng(0)
values = rng.lognormal(mean=1.0, sigma=2.0, size=len(genes))
keep = rng.random(len(genes)) > 0.1
pd.DataFrame({"gene": genes[keep], "value": values[keep]}).to_csv(
    sys.argv[2], sep="\t", header=False, index=False, float_format="%.4f"
)
PY
