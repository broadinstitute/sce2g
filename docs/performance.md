# Performance

Two chr22 K562 multiome clusters (example data of scE2G: 500 cells, 0.47 and 0.50 million
fragments; ABC scores for 3.8 million element-gene pairs genome-wide), `multiome_powerlaw_v3` and
`scATAC_powerlaw_v3`, on 8 CPUs.

| | Legacy scE2G (Snakemake, 4 threads) | sce2g |
|---|---|---|
| Both clusters, all outputs | 24 min (69 jobs) | 147 s |
| One cluster: predictions (MACS3 peaks) | | 51 s |
| One cluster: writing outputs (1.3 GB gzipped) | | 22 s |
| Peak memory | | 6.3 GB |

Predictions of one cluster from its legacy peaks (no peak calling) take 27 s:

| Stage | Time |
|---|---|
| reading fragments | 0.2 s |
| ABC (candidates, activity, 3.8 million pairs) | 2.9 s |
| features without RNA | 3.6 s |
| reading RNA counts (csv.gz) | 2.3 s |
| Kendall pairs, ATAC matrix, Kendall correlations | 4.5 s |
| ARC-E2G | 2.5 s |
| RNA features | 3.7 s |
| scores, two models | 4.5 s |

MACS3 takes the remaining 24 s with peak calling; on chr22-only data it runs on one chromosome,
so it does not use the threads.

## Where the time goes

- **Fragments** are read once (abc-model's {class}`abcmodel.signal.Fragments`: chromosomes and
  barcodes as integer codes) and kept in memory for ABC, MACS3 (reads passed in memory), the
  accessibility matrix and, with {func}`sce2g.predict.groups`, every group of a fragment file.
- **Intervals** of the same chromosome and gene are overlapped with integer keys: chromosome and
  gene codes move each group to its own coordinate range, and one sorted sweep finds all overlaps.
- **Kendall correlations** are computed by `fast_kendall_sc` (Rust, sparse, threads).
- **Tables** are formatted by pyarrow in row blocks on threads and gzip-compressed by ISA-L.
