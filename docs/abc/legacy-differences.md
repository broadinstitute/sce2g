# Differences from the legacy pipeline

`abc-model` 0.1 (the `legacy` branch of the abc-model repository) reproduces the legacy
[ABC pipeline](https://github.com/broadinstitute/ABC-Enhancer-Gene-Prediction) at commit `92ac503`.
This page lists every intended difference of 0.1; later changes are in the {doc}`changelog`.

## Validation

The legacy pipeline was run in a pinned environment (`validation/abc/pixi.toml`: Python 3.10.14,
pandas 2.2.2, NumPy 1.26.4, SciPy 1.13.1, pyranges 0.0.129, bedtools 2.26.0, MACS2 2.2.9.1,
Snakemake 7.32.4) on the chr22 example data. With the fixes below reverted by test shims
(`tests/abc/golden/legacy.py`), every output file is identical to the legacy one as written to disk:
all columns, at 6 decimals, ignoring row order.

| Configuration | Inputs | Result with the shims |
|---|---|---|
| a | DNase + H3K27ac BAM, intact Hi-C (`.hic` over HTTPS with hic-straw, local with hictkpy) | identical |
| b | ATAC tagAlign, powerlaw | identical |
| c | DNase + H3K27ac BAM, powerlaw | identical |
| d | as c, 2,000 strongest peaks (C and en_US locales) | identical |
| e | two DNase replicates + H3K27ac, powerlaw | identical |
| f | DNase and H3K27ac bigWig, powerlaw | identical |
| g | as c, with an expression table | identical |
| h | ATAC tagAlign + H3K27ac BAM, powerlaw | identical |
| scATAC | fragments of 2 cell groups, `flavor="abc"` | identical |
| genome | K562 DNase + H3K27ac BAM, whole genome, powerlaw (150,000 strongest peaks) | identical |

Peaks are taken from the legacy runs in these comparisons (see [peak calling](#peak-calling)).
The genome-wide run used the C locale, whose tie order the shims reproduce.
Smaller versions of b and c run in the unit tests (`tests/abc/data/mini`).

## Bug fixes

These change outputs. The last column describes the effect on the chr22 test data and on
default settings.

| Legacy behaviour | Legacy code | Now | Effect |
|---|---|---|---|
| The first gene of `UbiquitouslyExpressedGenes.txt` was read as a header and dropped | `neighborhoods.py:88` | all genes are read | `is_ue` of that gene (AARS); scores unchanged |
| tagAlign library size counted lines matching `chr[1-9]\|…\|chrX\|chrY` anywhere in the line, unlike BAM (all mapped records) | `neighborhoods.py:674` | number of reads in the file | RPM and RPKM of tagAlign runs with reads on other contigs (e.g. chrM); activity is rank-based with quantile normalization, so scores are unchanged |
| bigWig library size was the chromosome length times the mean over covered bases, and failed on chromosomes without data | `neighborhoods.py:687` | sum of the signal | RPM scale of bigWig runs |
| bigWig sums were written as text and parsed back by pandas, changing about a third of them in the last digit | `neighborhoods.py:463` | exact sums | order of tied RPKM quantiles of bigWig runs |
| chrX/chrY doubling through `awk` rounded non-integer counts to 6 significant digits | `neighborhoods.py:424` | exact doubling | bigWig and averaged counts on chrX/chrY |
| Strongest peaks were ranked with `sort -nr`, which reads `3.7e-05` as 3.7 and breaks ties by locale-dependent line order | `peaks.py:34` | numeric ranking, ties by genomic position | peaks kept at the cut-off; with 2,000 peaks on chr22, 1 of 2,142 regions differs; in the scE2G paper's K562 Xu run (en_US.UTF-8) the cut-off falls among 505 peaks of 237 reads, and the C locale keeps 9 of its 155,174 regions differently, sce2g's genomic-position order 116 |
| Summit windows within 250 bp of a chromosome end were clipped to `[1, size - 1]` (bedtools pads zero-length summits by 1 bp before `slop`) | `peaks.py:41` | clipped to `[0, size]` | regions at chromosome ends (2 chrM regions in the genome-wide K562 run) |
| Genes whose TSS window crossed a chromosome end were silently removed from `GeneList.txt` | `neighborhoods.py:180` | windows are clipped | none with the legacy gene files |
| Elements and promoters without reads got a quantile and a normalized activity above 0: quantile normalization maps the lowest rank to the lowest reference value | `neighborhoods.py:787` | quantile 0 and activity 0 without reads | genome-wide K562 scATAC: 112 of 161,478 elements, 1 of 109,401 links, AUPRC unchanged; scoring regions without data (e.g. other chromosomes in the chr22 example) no longer gives them activity |
| Self-promoters scored 1 even without activity | `predictor.py:514` | 1, or 0 when the activity is 0 | self-promoter links of genes whose promoter has no reads |
| `promoterSymbol` and `genicSymbol` were joined in random order | `neighborhoods.py:352` | sorted | text of these columns |
| Column order of `EnhancerList.txt` changed between runs | `neighborhoods.py:809` | fixed order | column order |
| `GenePredictionStats` was computed on thresholded pairs: `nEnhancersConsidered` counted predictions, `geneFailed` was always `False`, genes with only promoter predictions were missing | `filter_predictions.py:62` | computed on all pairs | this file |
| Threshold lookup: `avg` Hi-C never matched the table (fell back to 0.02), the Hi-C type was used without a Hi-C file, a threshold of 0 meant "automatic" | `rules/utils.smk:44` | corrected | threshold only in those cases |
| Expression tables with a header line were silently ignored | `neighborhoods.py:61` | error | — |
| The Hi-C chromosome naming (`chr1` or `1`) was guessed from the second chromosome of the file | `predictor.py:153` | matched by name | — |
| `tss_hic_contribution` was ignored for `.hic` files | `predictor.py:106` | applied | none at the default (100) |
| The variant-overlap file was made with shell commands whose errors were ignored, leaving a `.tmp` file | `getVariantOverlap.py` | computed in Python | — |
| Shell pipelines never checked exit codes | `peaks.py`, `neighborhoods.py` | no shell commands | — |
| QC peak metrics were computed on candidate regions; Hi-C QC sampling was not seeded | `rules/qc.smk`, `metrics.py:211` | peaks are used; seeded | `QCSummary` peak rows |
| The error for a missing DNase/ATAC file said both were given | `neighborhoods.py:750` | correct message | — |
| The powerlaw fit tool failed for Juicebox inputs | `compute_powerlaw_fit_from_hic.py:134` | {func}`sce2g.abc.contact.fit_powerlaw` reads `.hic` files | — |

## Other changes

- **Precision.** Legacy scripts exchanged text files rounded to 6 decimals, so predictions used
  rounded activities and thresholding used rounded scores. `abc-model` keeps full precision. On
  the test data `ABC.Score` and the predicted pairs are unchanged at 6 decimals;
  `activity_base_squared_enh` and a few numerators differ in the 6th decimal, and bedpe scores are
  written at full precision.
- **Columns.** The internal columns `enh_midpoint`, `enh_idx` and `gene_idx` no longer appear in
  powerlaw predictions.
- **Order.** Rows are sorted by chromosome (in chromosome-sizes order) and position.
- **Files.** The bedpe output is always gzipped; `parameters.predict.txt` and `params.txt` are
  replaced by `provenance.json`; gzip compression levels differ.
- **Workflow.** Snakemake is replaced by `sce2g abc run`, which reads its own config and sample
  table (legacy ones convert with `sce2g convert-config`) and writes one results folder per sample
  ({doc}`pipeline`).
- **Documentation.** The legacy methods page described interpolating Hi-C bins with low SCALE
  factors; neither pipeline does this, and the description was dropped.
- **Hi-C.** Local `.hic` files are read with hictkpy, URLs with hic-straw. The normalized counts
  are identical; the mean row sum is summed in a different order, which leaves the outputs
  unchanged at 6 decimals.
- **Dependencies.** bedtools, samtools and pyranges are no longer used. SciPy changed the formula of
  `interp1d` after version 1.13; `abc-model` uses the SciPy 1.13 formula for quantile normalization.

(peak-calling)=
## Peak calling

`abc-model` calls peaks with MACS3 (3.1 or later), in-process. With the ABC settings, MACS3 3.1.0
and the legacy MACS2 2.2.9.1 differ on the chr22 data:

| | DNase | ATAC |
|---|---|---|
| peaks (MACS3 / MACS2) | 26,510 / 26,612 | 20,297 / 20,961 |
| candidate regions with identical coordinates | 16,192 of 17,732 | 11,541 of 15,010 |
| legacy predictions with an overlapping new prediction for the same gene | 98.6% | 98.2% |

For legacy peaks, run MACS2 instead: `sce2g abc call-peaks --executable macs2` or
`peaks: {executable: macs2}` in the config.

## Kept as in the legacy pipeline

These are method conventions; the published thresholds were calibrated with them. See
{doc}`conventions` for the effect of changing them.

- The TSS of a minus-strand gene is its BED `end`.
- Counts on chrX and chrY are doubled.
- chrY is not scored.
- The Hi-C pseudocount, `min(powerlaw(d), powerlaw(5 kb))`, equals the powerlaw contact.
- Self-promoter numerators are part of the denominator before their scores are set to 1.
- All alignments are counted (no duplicate or secondary filtering), and the BAM library size is the
  number of mapped records.
- Zero-length reads count as 1 bp on each side when counting overlaps, as in bedtools
  `coverage` (the same padding is no longer applied when extending summits, see the table above).
- Column meanings are unchanged (names are snake_case since 0.2, see {mod}`sce2g.legacy`), e.g.
  `promoter_dhs_rpkm_quantile` (legacy `normalized_dhs_prom`) holds the promoter RPKM quantile.

## Checked and unchanged

- bedtools 2.26 `merge -o max` keeps full numeric precision.
- pyBigWig 0.3.22 and 0.3.26 compute identical sums.
