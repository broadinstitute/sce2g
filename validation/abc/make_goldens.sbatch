#!/bin/bash
#SBATCH -J abc-goldens
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o /scratch/%u/abc-model/logs/%x-%j.out
# Submit from the validation/ directory: sbatch make_goldens.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
pixi run --frozen bash make_goldens.sh
