#!/bin/bash
# Rebuild legacy golden outputs inside the legacy pixi env.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SHA=${ABC_LEGACY_SHA:-92ac503}
WORK=${ABC_WORK:-/scratch/$USER/abc-model}
CPUS=${SLURM_CPUS_PER_TASK:-4}
REPO=${ABC_LEGACY_REPO:-https://github.com/broadinstitute/ABC-Enhancer-Gene-Prediction.git}
export LEGACY=$WORK/legacy-src INPUTS=$WORK/validation-inputs
GOLDEN=$WORK/golden/$SHA

[ -d "$LEGACY" ] || git clone -q "$REPO" "$LEGACY"
git -C "$LEGACY" checkout -q "$SHA"
bash "$HERE/prepare_inputs.sh"

export CONFIGS=$GOLDEN/configs
mkdir -p "$CONFIGS"
for f in "$HERE"/configs/*.in; do
  envsubst '${LEGACY} ${INPUTS} ${CONFIGS}' < "$f" > "$CONFIGS/$(basename "${f%.in}")"
done

snake() {
  local config=$1 out=$2
  sed "s|\${OUT}|$out|" "$CONFIGS/$config.yaml" > "$CONFIGS/$config.$(basename "$out").yaml"
  (cd "$LEGACY" && snakemake -j "$CPUS" -F --configfile "$CONFIGS/$config.$(basename "$out").yaml")
}

snake main "$GOLDEN/main"
LC_ALL=C snake topn "$GOLDEN/topn_C"
LC_ALL=en_US.UTF-8 snake topn "$GOLDEN/topn_enUS"
OUT=$GOLDEN/manual PEAKS=$GOLDEN/main/c_dhs_k27/Peaks/macs2_peaks.narrowPeak.sorted \
  bash "$HERE/run_manual.sh"

pixi list --manifest-path "$HERE/pixi.toml" > "$GOLDEN/versions.txt"
printf 'legacy_sha\t%s\ndate\t%s\nhost\t%s\n' "$SHA" "$(date -Is)" "$(hostname)" > "$GOLDEN/info.tsv"
(cd "$GOLDEN" && find main topn_C topn_enUS manual -type f ! -name '.snakemake_timestamp' -print0 \
  | sort -z | xargs -0 sha256sum > manifest.sha256)
echo "goldens written to $GOLDEN"
