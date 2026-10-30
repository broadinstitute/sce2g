# Methods

For each cell cluster:

1. **ABC.** Fragments on the reference chromosomes are split at their midpoint into two reads
   (as scE2G's tagAlign files). {mod}`sce2g.abc` calls peaks with MACS3, builds candidate elements, and
   computes element and gene activity and ABC scores with powerlaw or Hi-C contact
   ({func}`sce2g.elements.abc`). Pairs whose gene promoter is inactive are set aside.
2. **Kendall correlations** (models with RNA). Each peak is paired with the target genes of the
   ABC elements it overlaps. Up to `max_cells` cells are drawn as R's `sample` with seed 123. A
   binary peak-by-cell matrix is built from the fragments (a fragment overlapping a peak by at
   least 1 bp counts). RNA counts are log-normalized as Seurat's `NormalizeData`
   (`log1p(x / total * 10^4)`), genes are matched to the annotation by Ensembl ID
   (see below), and Kendall's tau-b is computed per pair with
   `fast_kendall_sc`.
3. **ARC-E2G.** Each element takes the largest Kendall correlation of the peaks overlapping it,
   for the same gene. With `b` the slope of standardized log ABC on standardized Kendall over pairs
   with both, `ARC = exp(log ABC + Kendall · sd(log ABC) / sd(Kendall) · b)`.
4. **Features.** Number of candidate elements between element and TSS, number of TSS regions
   between them (from the far edge of the element, as the v3 models were trained), number and
   sum of the activity of elements within 5 kb, ubiquitously expressed genes, each pair's Kendall
   and ARC-E2G, and the RNA metrics of its gene (from the RNA matrix, as in `genes.parquet`).
   Interaction terms are added and missing values filled as in the model's feature table.
5. **Scores.** `e2g_score` is the logistic regression on `log(|x| + 0.01)` of the features.
   Scores are mapped onto the model's reference distribution by quantile (`e2g_score_qnorm`), and
   set to 0 for genes below the model's pseudobulk TPM threshold. Pairs at or above the model
   threshold are kept; promoters only as self-promoters.

Genes are identified by Ensembl ID (without version) in every step; the annotation's gene names
are kept for display. RNA matrices are matched to the annotation by their Ensembl IDs when they
have them, otherwise by gene name through the GENCODE v43 name table (IDs with a single name
there), and the CRISPR benchmark by its `measuredGeneEnsemblId` column, or by its gene symbols in the TSS
annotation when it has none.

The models are the scE2G v3 models; their coefficients were exported from the pickled scikit-learn
models (`validation/export_models.py`) and give the same scores as `predict_proba`.

## Kendall background

With `kendall_null` (`trans`, `far_cis` or `both`; {func}`sce2g.predict.cluster`, `sce2g run`),
the Kendall correlations are calibrated against correlations of pairs that cannot be cis-regulatory
({mod}`sce2g.background`). It is off by default and does not change the scores of the models.
It needs RNA counts and a model that uses Kendall correlations; otherwise it is ignored, with a
warning.

- **Background tests.** Genes and peaks of the tested pairs (those with a Kendall correlation)
  are the pools. Each gene is correlated with 100 peaks of a null, with the cells of its cis
  correlations:
  - `trans`: distinct peaks on other chromosomes;
  - `far_cis`: peaks on the gene's chromosome whose midpoint is at least 10 Mb from its TSS,
    drawn with repeats. Confounders acting along a chromosome, such as copy number in aneuploid
    cells, are then in the background too.

  Draws use seed 0 for each null. Genes with fewer than 100 peaks on other chromosomes (trans)
  or none 10 Mb away (far-cis) get no statistics, with a warning. This gene side costs about an
  eighth of the cis correlations per null.
- **Statistics** (`genes.parquet`, `kendall_null_<stat>_<null>`): the mean and standard
  deviation of the gene's background correlations; the call cutoff, the 99th percentile of the
  background correlations of all genes (the gene side only, so it does not depend on the
  specificity report); and the gene's call rate, the fraction of its background at or above the
  cutoff.
- **Predictors.** `kendall_z_<null>` is `(kendall - mean) / sd`, where `kendall` is the largest
  correlation of the element's peaks and `sd` is at least the median standard deviation of the
  genes with a background (parameter `sd_floor`: `median`, the default, or `none` for the
  gene's own). The floor keeps genes with a narrow background from turning small correlations
  into large z. Within a gene z grows with Kendall, so this is also the largest z of those
  peaks. It is missing without a correlation or a background (with `none`, also without a
  spread; filled with 0). `arc_z_<null>` combines it with ABC as ARC-E2G combines Kendall.
  Models fit `log(|x| + 0.01)`, so a strongly negative z of `kendall_z_<null>` alone counts as
  much as a positive one.
- **Specificity report** (`specificity`): each peak is also correlated with 50 genes of the null
  (the element side, about 70 % of the cis correlations). A peak is broad when its calls
  exceed the element side's call rate (one-sided binomial test, p < 10⁻³). Per bin of distance
  between peak midpoint and TSS (0–10 kb, 10–50 kb, 50–100 kb, 100–250 kb, 250 kb–1 Mb and
  beyond), the cis call rate of genes with a background is compared with the background rate
  (each gene's call rate, averaged over its cis tests): links above background are
  `(cis rate - background) / cis rate`, with 95 % intervals from 1,000 bootstrap draws of the
  peaks. Rows `without_broad` leave broad peaks out of both sides, with the cutoff and the flags
  fixed. `sce2g run` writes `specificity/distance.tsv.gz` and `specificity/peaks.parquet`.
