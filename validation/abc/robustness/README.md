# ABC robustness to peak calling

How much ABC moves when the element set does, on the scE2G paper's three K562 inputs (Xu, Wang,
IGVF; paths in `common.py`, data in `validation/paper/README.md`). Activity always comes from all
fragments of the dataset; only the elements change.

| Element set | Peaks |
|---|---|
| `paper_macs2` | the paper's MACS2 peaks (reference) |
| `macs3` | MACS3 on all fragments, p 0.1 (sce2g's default) |
| `macs3_p01` | MACS3 on all fragments, p 0.01 |
| `sub50_s1`, `sub50_s2` | MACS3 on a random half of the fragments |
| `half_a`, `half_b` | MACS3 on the fragments of a random half of the barcodes |
| `macs3_n100k`, `macs3_n200k` | `macs3` with 100,000 or 200,000 strongest peaks instead of 150,000 |

```bash
OUT=/scratch/$USER/sce2g/abc_robustness
sbatch -J peaks -c 4 --mem 64G -t 2:00:00 run.sbatch WORKTREE peaks.py $OUT K562_Wang half_a 4
sbatch -J abc -c 4 --mem 64G -t 2:00:00 run.sbatch WORKTREE abc_pairs.py $OUT K562_Wang half_a 4
sbatch -J metrics -c 2 --mem 48G -t 2:00:00 run.sbatch WORKTREE metrics.py $OUT K562_Wang abc
```

`peaks.py` calls a peak set, `abc_pairs.py` scores one element set with the variant of its
branch (`VARIANT`), and `metrics.py` compares variants: AUPRC on the CRISPR pairs (CRISPR
elements scored by the max or the sum of their elements, or by the sum weighted by the share of
each element inside the CRISPR element), and, against the paper's peaks, the per-pair Spearman
correlation, median |log2 ratio|, agreement of the top links and identical elements.
