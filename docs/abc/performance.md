# Performance

K562 DNase-seq (ENCFF860XAE) and H3K27ac ChIP-seq (ENCFF790GFL), whole genome, powerlaw contact,
on 8 CPUs. Legacy: Snakemake pipeline at commit `92ac503` in its pinned environment
(`validation/abc/bench_genome.sh`).

| Step | Legacy | sce2g |
|---|---|---|
| Peak calling (MACS2 2.2.9.1 / MACS3 3.1.0) | 320 s | 21 s |
| Candidate regions | 209 s | 5 s |
| Element and gene activity | 196 s | 2 s |
| Predictions (13.6 million pairs, written as `.tsv.gz`) | 743 s | 10 s |
| Thresholding | 59 s | 3 s |
| QC | 4 s | 2 s |
| **Total** (`sce2g abc run`) | **1,534 s** | **42 s** |

The candidate-region time of sce2g includes reading both BAM files once; later steps reuse
the reads in memory.

## Where the time goes

- **BAM files** are decoded without one Python object per read. BGZF blocks are inflated by
  libdeflate (bundled in the `deflate` package) and the records are decoded by numba kernels,
  both on threads; the read intervals are the same as with pysam. The 41.6 million records of the
  DNase-seq BAM file (1.6 GB) are read in 3 s instead of 23 s with pysam in 8 processes. Files
  that are not plain BGZF-compressed BAM are read with pysam.
- **Peak calling** is MACS3's own: threads to read the input and worker processes to call peaks,
  up to `threads` (the config's `threads`, or `--threads`).
  Fragments are passed to MACS3 in memory as the reads of ABC's tagAlign conversion (a + read
  at each start, a - read at each end), without writing or parsing text.
- **Tables** are formatted by numba kernels and gzip-compressed by ISA-L, both on threads, with
  the same text as pandas `to_csv`. A float is written from `round(x * 1e6)` when that is its
  exact rounding to 6 decimals, and by Python otherwise (about 1 value in 10,000).

## Notebooks

Jupyter and marimo kernels run several Python threads, and MACS3 starts its worker processes only
from a process with a single Python thread. When other threads are running,
{func}`sce2g.abc.peaks.call` therefore runs MACS3 in a child Python process. Genome-wide on
4 CPUs, peak calling takes 36 s from the command line, 37 s in a notebook, and 96 s if MACS3 ran
in the notebook's own process. BAM reading and table writing use threads and run at the same speed
in a notebook as on the command line.
