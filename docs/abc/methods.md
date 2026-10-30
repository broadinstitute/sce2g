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
   500 bp (unless split, step 5): in the scE2G paper's K562 Xu run the median is 920 bp and 40 %
   are longer than 1 kb, most of them single peaks with several summits.
4. **Exclusion list and promoters.** Regions overlapping the exclusion list are removed.
   The TSS ± 250 bp of every gene is added (even if in the exclusion list), and overlapping regions are merged again.
5. **Summit split** (`split_summits`, off by default). Each element, TSS windows included, is cut
   halfway between consecutive summits of the kept peaks (step 2) inside it, at
   $\lfloor (a + b) / 2 \rfloor$ for summits $a < b$ (each position once); only cuts strictly
   inside the element are kept. Elements with fewer than two summits stay whole, and a TSS window
   merged into an element extends its outer piece. Only the summits of regions kept after the
   exclusion list cut, so a TSS window over an excluded region stays whole; a TSS window joining
   two summit windows is cut halfway between their summits. Pieces can be shorter than 500 bp. In
   `elements.abc` (`predict.cluster`, `sce2g run`) and `sc.predict_groups`, each read then counts
   in the element holding its midpoint $s + \lfloor (e - s) / 2 \rfloor$, so a read that crosses a
   cut counts once; the peak ranking, gene bodies and promoters keep overlap counts.
   `sce2g abc quantify` counts by overlap, so there a read that crosses a cut counts in both
   pieces, and it refuses the rank method for book-ended elements.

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

This rank method matches absolute ranks. The K562 reference has 132,610 non-promoter ranks and its
extrapolation reaches 0 near rank 143,500, so in larger element sets the weakest elements get 0;
summit-split elements (step 5) are such sets, and the rank method refuses them. With
`qnorm_method="quantile"`, $\hat{x} = \max\left(0,\; g_{\mathrm{ref}}(q)\right)$, where
$g_{\mathrm{ref}}$ interpolates the reference signal as a function of the reference quantile, which
does not depend on $n$.

**Cut-site density** (`accessibility_measure="density"`, fragment files only). Tn5 cut sites
(fragment start and end − 1) are counted in 10 bp bins and smoothed with a Gaussian kernel of
σ = 100 bp truncated at 4σ. The density of an element is the maximum of the smoothed counts $k_b$
over its bins, doubled on chrX and chrY, per 500 bp and per million cut sites:

$$
D = 10^6 \, \frac{500}{10} \, \frac{\max_b k_b}{2 N_{\mathrm{fragments}}}.
$$

It is stored as `element_atac_density` and normalized in place of the accessibility RPM; H3K27ac,
gene bodies and promoters keep read counts, and elements without reads still get 0.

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
