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

All fixes are on and cannot be turned off; results therefore differ from legacy scE2G. The
validation above re-creates the legacy behaviours with test shims only. Effects are measured on
chr22 cluster 1 (legacy peaks, `multiome_powerlaw_v3` and `scATAC_powerlaw_v3`); "links" are
thresholded pairs. With all fixes, cluster 1 has 4,661 multiome links (legacy 1,041) and 19,907
scATAC links (legacy 28,776); cluster 2 has 4,151 (1,086) and 20,519 (29,107). Most of the change
comes from the example's reads covering chr22 only: legacy gave the promoters of the genes on the
other chromosomes an activity above 0 and scored their self-promoter pairs 1 (on cluster 1, 20,230
of its scATAC links and 48 of its multiome links), which lowers the quantiles of the chr22 pairs.
Legacy has 993 multiome and 8,546 scATAC links on chr22; all sce2g links are on chr22.

### Expression of the wrong gene (ARC-E2G)

- **Problem.** `compute_arc_e2g.R:121` looks up the RNA metrics of each pair with
  `df.gene_exp[pairs$TargetGene, ]`. For a gene that is not a row name, R's `[.data.frame` falls
  back to partial matching and returns the row of the only gene whose name starts with it: a gene
  without RNA data gets the expression of another gene (GNB1 gets GNB1L's).
- **Effect.** 10,660 pairs of 69 genes get another gene's `RNA_meanLogNorm`,
  `RNA_pseudobulkTPM` and `RNA_percentCellsDetected`; these genes pass the TPM filter they should
  fail. All 51 multiome links of legacy that sce2g does not have are to such genes. scATAC models
  do not use RNA.
- **Fix.** Exact gene names; genes without RNA data get missing values, filled as the feature
  table says.

### Closed-interval overlaps

- **Problem.** GenomicRanges treats BED coordinates as closed intervals, so an element and a peak
  (or two elements) that only touch are counted as overlapping: in peak-gene pairing
  (`make_kendall_pairs.R:26`), in the largest Kendall correlation of an element
  (`compute_arc_e2g.R:35`) and in the external-feature merge (`merge_external_features.R`).
- **Effect.** The largest Kendall correlation differs for 148 pairs (98 get one only from a
  touching peak), which changes their ARC-E2G score; links unchanged. No touching intervals occur
  in the pairing and external merge of the example data.
- **Fix.** Half-open overlaps.

### Fragments outside the peak in the ATAC matrix

- **Problem.** Signac's `FeatureMatrix` queries fragments from peak start - 1, so a fragment
  ending at the base before the peak counts as accessible.
- **Effect.** 93 of 230,684 non-zero entries of the peak-by-cell matrix; Kendall correlations of
  the affected peaks change, links unchanged.
- **Fix.** Fragments that overlap the peak.

### `isSelfGenic` never true

- **Problem.** ABC `9574a53` tests whether a genic element contains the whole body of its gene,
  because the start and end columns of the gene table were swapped in a rename (ABC `e6a0c0f`; the
  original `29caf8f` was correct). An element of a few hundred bp almost never contains a gene.
- **Effect.** `isSelfGenic` is false for every pair in legacy and true for 7,313 pairs in sce2g.
  The v3 models do not use it.
- **Fix.** True when a genic element overlaps the body of its own gene.

### Missing values in aggregated external features

- **Problem.** The external merge aggregates with R's `mean`/`max`, which return `NA` when any
  aggregated value is `NA`.
- **Effect.** None on the example data (no aggregated group has a missing value).
- **Fix.** Aggregates of the available values.

### RNA metrics only for genes with a Kendall correlation

- **Problem.** Legacy scE2G joined the RNA metrics to the pairs through the Kendall table, so a
  gene without any Kendall correlation (no peak paired with it, or all its peaks constant across
  the cells) got no RNA metrics, filled with 0, and the TPM threshold removed its links although
  the gene is expressed.
- **Effect.** None on the chr22 genes of the example (the 99 such genes have a TPM below 1).
  Genome-wide, expressed genes keep links that the TPM threshold removed.
- **Fix.** The RNA metrics come from the RNA matrix for every gene; the Kendall table only
  gives the Kendall correlations and ARC-E2G. The golden tests keep the legacy join.

### ABC steps

The fixes of the ABC rewrite apply (the first ubiquitously expressed gene, tagAlign library size,
and others); see {doc}`abc/legacy-differences`.

## Legacy behaviours kept

- **`n_tss_between` (`numTSSEnhGene`) counts from the far edge of the element** (from the TSS to
  the element end, or from the element start to the TSS), so TSS regions inside the element count
  as between element and gene. The v3 models were fitted on this count. Counting from the
  midpoint with them drops links: 664 of 59,116 multiome and 1,183 of 120,964 scATAC links of the
  scE2G paper's K562 predictions (IGVF), recomputed from their own inputs. Models record the
  predictor parameters they were trained with (`params` in `model.json`; `anchor="far"` for the
  v3 models) and predictions use them; `"midpoint"`, `"near"`, `"start"` and `"end"` are for
  models trained with them. The far span keeps a legacy truncation: for a gene downstream of an
  element of odd length it ends 1 bp before the TSS (225 of the 11.5M K562 pairs count one TSS
  region fewer than from the midpoint).

## Other differences

- **Peaks** are called with MACS3 3.1 instead of MACS2 (see {doc}`abc/legacy-differences`). On the chr22 example,
  this changes most candidate elements; the validation above uses the legacy peaks.
- **Gene names** of RNA matrices are mapped to the annotation with the GENCODE v43 name
  table; a GTF can be given instead (`gtf=`). The legacy GTF is the same release.
- **Gene classes** (`gene_is_ubiquitous_uniform`, `promoter_is_p2`) are joined to the pairs by
  `gene_id`; legacy joined them by gene name. The class table (RefSeq names) gets its IDs once,
  from the gene annotation by name and chromosome
  ({func}`sce2g.legacy.convert_table`); with the reference annotation the classes are the same.
- **Output files**: see {doc}`pipeline`.
