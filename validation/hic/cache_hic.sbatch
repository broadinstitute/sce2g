#!/bin/bash
#SBATCH -o /scratch/%u/sce2g/logs/%x-%j.out
# Runs cache_hic.py with this worktree's environment (it has hic-straw) and reports time and memory:
#   sbatch -J NAME -c 1 --mem M -t T cache_hic.sbatch HIC OUT [CHROM ...]
set -uo pipefail
tree=$(cd "$(dirname "$0")/../.." && pwd)
py=$(cd "$tree" && pixi run --frozen which python)
git -C "$tree" log --oneline -1
start=$(date +%s)
PYTHONPATH="$tree/src" "$py" -s -u "$tree/validation/hic/cache_hic.py" "$@"
status=$?
cgroup=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
echo "exit $status, $(( $(date +%s) - start )) s, peak memory $(( $(cat "$cgroup/memory.peak") / 1024**3 )) GB"
exit $status
