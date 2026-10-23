# Differences from legacy scE2G

`sce2g` reproduces [scE2G](https://github.com/EngreitzLab/scE2G) at commit `b76d206` (with
ENCODE_rE2G `5930e746` and ABC `9574a53`). This page lists every intended difference.

## Validation

Legacy scE2G was run with its own conda environments (`validation/`) on the two chr22 multiome
example clusters with the `multiome_powerlaw_v3` and `scATAC_powerlaw_v3` models, and on cluster 1
with Hi-C contacts (K562 intact Hi-C, ENCFF621AIY, in place of the megamap file) and the
`multiome_megamap_v3` and `scATAC_megamap_v3` models. With the fixes
below reverted by test shims (`tests/golden/legacy.py`) and the legacy peaks, every intermediate
table has the same rows and values as the legacy one as written to disk, except for floating-point
rounding in two places:

| Stage | Result with the shims |
|---|---|
| candidate elements, element and gene activity, ABC pairs | identical (6 decimals) |
| Kendall pairs, ATAC matrix, RNA metrics | identical |
| Kendall correlations | identical except 6 and 8 values that differ in the last bit |
| ARC-E2G | identical up to 1e-14 relative (R's `lm` and `sd` round differently) |
| features: `ActivityOnly` | identical (15 digits, as written) |
| features: `genomewide_features` | identical (6 decimals) |
| `E2G.Score` | identical (6 decimals) |
| `E2G.Score.qnorm` | identical, except one tie group of cluster 2 (below) |
| thresholded predictions | identical |

`E2G.Score.qnorm` is computed from average ranks, so pairs with equal scores share one quantile.
In cluster 2, about 14,000 pairs share one score. Last-bit differences in the ARC-E2G inputs
(above) make one of them differ, which moves the quantile of the whole group. The thresholded
predictions are unchanged.

## Bug fixes

These change outputs. Effects were measured on cluster 1 (legacy peaks) by adding each legacy
behaviour back on its own; links are thresholded pairs.

| Legacy behaviour | Legacy code | Now | Effect |
|---|---|---|---|
| Gene expression metrics were looked up with R's `df[genes, ]`, which falls back to partial matching of row names: genes not in the RNA matrix took the values of another gene whose name starts with theirs (e.g. GNB1 got GNB1L's) | `compute_arc_e2g.R:121` | exact gene names | 69 genes; multiome links 1,041 → 990 (all 51 removed links are to such genes); scATAC unchanged |
| Peaks and elements were overlapped as closed intervals (GenomicRanges on BED coordinates), so elements touching a peak were paired with it | `make_kendall_pairs.R:26`, `compute_arc_e2g.R:35`, `merge_external_features.R` | half-open overlaps | more Kendall pairs and ARC inputs from adjacent elements; links unchanged |
| Signac queried fragments from the peak start - 1 | Signac `FeatureMatrix` | fragments overlapping the peak | 93 of 230,684 matrix entries; links unchanged |
| `isSelfGenic` tested whether the element contained the whole gene body (swapped columns in ABC `e6a0c0f`) | ABC `9574a53` | element overlaps its own gene body | `isSelfGenic` of genic elements; not a feature of the v3 models |
| External features of a pair were the R `mean` of the overlapping ARC pairs, `NA` if any was `NA` | `merge_external_features.R` | mean of the available values | values of a few pairs before NA filling; links unchanged |

## Other differences

- **Peaks** are called with MACS3 3.1 instead of MACS2 (see abc-model). On the chr22 example,
  this changes most candidate elements; the validation above uses the legacy peaks.
- **ABC** steps are abc-model 0.1, with its own documented fixes (the first ubiquitously expressed
  gene, tagAlign library size, ...), reverted by its shims in the validation.
- **Gene names** of RNA matrices are mapped to the annotation with the packaged GENCODE v43 name
  table; a GTF can be given instead (`gtf=`). The legacy GTF is the same release.
- **Output files** keep floats in their shortest exact form (legacy: 15 significant digits in R
  steps, 17 in Python steps) and missing values as empty fields (`NA` in R steps). Boolean
  columns are `true`/`false`.
- **`numTSSEnhGene`** keeps the legacy span by default (`tss_anchor="far"`: from the TSS to the
  far edge of the element, with the TSS end taken as the element midpoint plus `distance` for
  elements upstream of the gene); `"near"`, `"midpoint"`, `"start"` and `"end"` count from that
  element position instead.
