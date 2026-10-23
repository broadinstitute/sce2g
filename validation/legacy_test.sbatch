#!/bin/bash
#SBATCH -J sce2g-legacy-test
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 6:00:00
#SBATCH -o /scratch/%u/sce2g/logs/%x-%j.out
# Run the legacy scE2G end-to-end test (chr22p) in /scratch/$USER/sce2g/legacy-src.
set -euo pipefail
SCE2G=${SCE2G:-$HOME/git/sce2g}
export CONDA_PKGS_DIRS=/scratch/$USER/sce2g/conda-pkgs
cd /scratch/$USER/sce2g/legacy-src
pixi run --manifest-path "$SCE2G/validation/pixi.toml" python -m pytest -x -v tests/test_sce2g_apply.py
