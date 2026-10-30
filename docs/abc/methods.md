# Methods

This page describes the computations exactly as implemented.
Defaults are given in parentheses.

## Candidate elements

1. **Peaks.** MACS3 `callpeak` on the accessibility reads with
   `-p 0.1 --shift -75 --extsize 150 --nomodel --keep-dup all --call-summits`
   (`-f BED` for tagAlign files). Peaks on chromosomes absent from the chromosome-sizes file are dropped.
2. **Strongest peaks.** Reads are counted in each peak (averaged over replicates).
   Overlapping peaks are merged, keeping the maximum count, and the $N$ peaks with most reads are kept
   ($N$ = 150,000).
3. **Summit windows.** Each summit of the kept peaks (a peak can have several) is extended by
   250 bp on both sides. Overlapping or adjacent windows are merged, so elements are at least
   500 bp: in the scE2G paper's K562 Xu run the median is 920 bp and 40 % are longer than 1 kb,
   most of them single peaks with several summits.
4. **Exclusion list and promoters.** Regions overlapping the exclusion list are removed.
   The TSS ± 250 bp of every gene is added (even if in the exclusion list), and overlapping regions are merged again.

## Activity

For each assay (DNase-seq or ATAC-seq, and optionally H3K27ac ChIP-seq) and each input file $f$ with
$N_f$ total reads, the read count $c$ of an element of length $L$ gives

$$
\mathrm{RPM} = 10^6 \, \frac{c}{N_f}, \qquad \mathrm{RPKM} = 10^3 \, \frac{\mathrm{RPM}}{L}.
$$

Counts on chrX and chrY are doubled. With several files per assay, the assay RPM is the mean of the file RPMs.

**Quantile normalization.** Promoter and non-promoter elements are normalized separately to a K562
reference. Within a class of $n$ elements, an element with signal rank $r$ (average ties) has quantile
$q = r / n$ and normalized signal

$$
\hat{x} = \max\left(0,\; f_{\mathrm{ref}}\big((1 - q)\, n\big)\right),
$$

where $f_{\mathrm{ref}}$ linearly interpolates (and extrapolates) the reference signal as a function of
the reference rank. ATAC-seq uses the DNase-seq reference when the reference has no ATAC column.
Elements without reads have normalized signal 0, and regions without reads have RPM and RPKM
quantile 0 (ties are otherwise ranked by their average rank).

**Activity.**

$$
A = \sqrt{\hat{x}_{\mathrm{H3K27ac}} \, \hat{x}_{\mathrm{access}}} \quad \text{or} \quad A = \hat{x}_{\mathrm{access}}
\ \text{without H3K27ac.}
$$

**Element classes.** An element is a *promoter* if it overlaps a TSS ± 500 bp, otherwise *genic* if it
overlaps a gene body, otherwise *intergenic*.

## Genes

The TSS is the gene start on the + strand and the gene end on the − strand.
Reads are counted over gene bodies and over TSS ± 500 bp. The promoter activity quantile is the
percentile rank of

$$
(10^{-4} + q_{\mathrm{H3K27ac}}) \, (10^{-4} + q_{\mathrm{access}}),
$$

where $q$ are the RPKM quantiles at the TSS; promoters without reads have quantile 0. A gene is *expressed* if its expression is ≥ 1, or if it has
no expression value and its promoter activity quantile is ≥ 0.3. Only chromosomes with both genes and
elements are scored; chrY is skipped.

## Contact

**Powerlaw.** At distance $d$ (element midpoint to TSS):

$$
C_{\mathrm{pl}}(d) = \exp\big(s - \gamma \ln(\max(d, 5000) + 1)\big),
$$

with $\gamma$ = 1.0242 and $s$ = 5.9595 (fit to averaged Hi-C). The reference powerlaw uses
$\gamma_{\mathrm{ref}}$ = 0.87 and $s_{\mathrm{ref}} = -4.80 + 11.63 \, \gamma_{\mathrm{ref}}$.

**Hi-C.** SCALE-normalized observed contacts at 5 kb resolution, binned by element midpoint and TSS:

1. Each diagonal bin is replaced by the maximum of its two neighbouring bins.
2. Contacts are divided by the mean row sum of the matrix.
3. Genes whose self-promoter contacts sum to less than 0.01 use $C_{\mathrm{pl}}$ for all their pairs.
   Missing contacts are 0.
4. Contacts are rescaled to the reference powerlaw, $C \leftarrow C \, C_{\mathrm{pl,ref}}(d) / C_{\mathrm{pl}}(d)$.
5. A pseudocount $\min\big(C_{\mathrm{pl}}(d),\, C_{\mathrm{pl}}(5000)\big)$ is added.

**Hi-C cache.** `validation/hic/cache_hic.py` writes the contacts of a `.hic` file after steps 1
and 2, within 5 Mb, to a directory: one `<chrom>.parquet` per chromosome (`bin1`, `bin2`,
`contact`) and a `manifest.json` with the source, its size (and ETag for a URL), resolution,
normalization, TSS contribution (`tss_hic_contribution`), maximum distance and chromosome
lengths. {class}`sce2g.abc.contact.HiC` reads the directory in place of the file and gives the
same contacts and powerlaw fit, so a remote `.hic` file is streamed only once. Contacts beyond
the maximum distance raise an error.

## ABC score

For every element within 5 Mb of the TSS of an expressed or non-expressed gene $G$:

$$
\mathrm{ABC}(E, G) = \frac{A_E \, C_{E,G}}{\sum_{e} A_e \, C_{e,G}}.
$$

The sum runs over all elements within 5 Mb of the same TSS. Elements of class *promoter* within
± 500 bp of the gene's own TSS (*self-promoters*) are then set to 1, or 0 when their activity is 0. The powerlaw score
(`powerlaw_abc_score`, written with Hi-C) is computed the same way with $C = C_{\mathrm{pl}}$.

## Thresholding

Predictions are the pairs with score strictly above a threshold. Promoter elements are dropped except
self-promoters. The default threshold depends on the inputs:

| Accessibility | H3K27ac | Contact | Threshold |
|---|---|---|---|
| DNase | yes | Hi-C | 0.027 |
| DNase | no | Hi-C | 0.024 |
| DNase | yes | powerlaw | 0.017 |
| DNase | no | powerlaw | 0.016 |
| ATAC | yes | Hi-C | 0.025 |
| ATAC | no | Hi-C | 0.021 |
| ATAC | yes | powerlaw | 0.016 |
| ATAC | no | powerlaw | 0.013 |
