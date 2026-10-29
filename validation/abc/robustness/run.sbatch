#!/bin/bash
#SBATCH -o /scratch/%u/sce2g/logs/%x-%j.out
# Runs a script of this folder with the sce2g environment and the code of a worktree, and
# reports time and peak memory:
#   sbatch -J NAME -c N --mem M -t T run.sbatch WORKTREE SCRIPT.py ARGS...
set -uo pipefail
py=${SCE2G_PYTHON:-/data/pixi-cache/$USER/envs/sce2g-1287335905039495775/envs/default/bin/python}
tree=$(realpath "$1")
script=$2
shift 2
git -C "$tree" log --oneline -1
start=$(date +%s)
PYTHONPATH="$tree/src" "$py" -s -u "$tree/validation/abc/robustness/$script" "$@"
status=$?
cgroup=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
echo "exit $status, $(( $(date +%s) - start )) s, peak memory $(( $(cat "$cgroup/memory.peak") / 1024**3 )) GB"
exit $status
