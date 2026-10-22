# Performance

K562 DNase-seq (ENCFF860XAE) and H3K27ac ChIP-seq (ENCFF790GFL), whole genome, powerlaw contact,
on 8 CPUs. Legacy: Snakemake pipeline at commit `92ac503` in its pinned environment
(`validation/bench_genome.sh`).

| Step | Legacy | abc-model |
|---|---|---|
| Peak calling (MACS2 2.2.9.1 / MACS3 3.1.0) | 320 s | 20 s |
| Candidate regions | 209 s | 28 s |
| Element and gene activity | 196 s | 5 s |
| Predictions (13.6 million pairs, written as `.tsv.gz`) | 743 s | 30 s |
| Thresholding | 59 s | 5 s |
| QC | 4 s | 2 s |
| **Total** | **1,534 s** | **91 s** |

The candidate-region time of `abc-model` includes reading both BAM files once; later steps reuse
the reads in memory. BAM chromosomes are read in parallel processes.

On the chr22 example, two biosamples (DNase + H3K27ac, ATAC) run in 42 s including peak calling.
