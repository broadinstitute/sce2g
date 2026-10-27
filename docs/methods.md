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
