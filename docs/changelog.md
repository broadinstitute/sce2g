# Changelog

## Unreleased

Breaking changes; results differ from 0.1 and legacy scE2G.

- Genes are matched by Ensembl ID everywhere (peak-gene pairs, RNA matrices, ARC-E2G,
  features, gene classes, the CRISPR overlap, gene lists and statistics); gene names are only
  shown. RNA matrices with Ensembl IDs (10x `.h5` and directories, AnnData `var["gene_ids"]`)
  are matched by ID; others by name through the GENCODE v43 names (or `gtf=`).
- `numTSSEnhGene` counts from the element midpoint (`tss_anchor="midpoint"`), no longer
  counting TSS regions inside the element.
- Tables of all pairs are Parquet with floats at 3 significant digits
  (`EnhancerPredictionsAllPutative.parquet`, `Pairs.Kendall.parquet`, ARC, `genomewide_features`,
  `scE2G_predictions.parquet`); `sce2g train` reads Parquet or text.
- `PairName` of Kendall pairs is `<peak>_<Ensembl ID>`.
- Reference files and models are no longer part of the package; they are read from a
  reference directory (`$SCE2G_DATA`, see {doc}`install`). Gene bodies and TSS regions come
  from abc-model's reference directory. Requires abc-model 0.2 (genes by Ensembl ID).
- Fragments are abc-model's `abcmodel.signal.Fragments` (integer chromosome and barcode codes;
  `sce2g.elements.Fragments` is the same class); `#` header lines of Cell Ranger fragment files
  are skipped. `elements.abc` takes a `Fragments` instead of three arrays, MACS3 gets the reads
  in memory, and `ABC.reads` is gone.
- The pixi environment has snapatac2, with its MACS3 requirement overridden to MACS3 3.1.

## 0.1.0 (2026-10-23)

Legacy-compatible release of the Python rewrite of scE2G (commit `b76d206`, with ENCODE_rE2G
`5930e746` and ABC `9574a53`). With the shims in `tests/golden/legacy.py`, thresholded predictions
are identical to legacy scE2G on the chr22 example clusters (powerlaw and Hi-C models); see
{doc}`legacy-differences`.

- Prediction for scATAC and multiome clusters on top of abc-model 0.1: Kendall correlations,
  ARC-E2G, rE2G features and the four v3 models; no R, Snakemake or ENCODE_rE2G.
- `sce2g run` reads the legacy config and cluster table and writes the legacy results layout;
  `sce2g predict`, `sce2g train` and {func}`sce2g.predict.groups` for notebooks.
- Training: CRISPR overlap, leave-one-chromosome-out logistic regression, metrics, thresholds.
- Two chr22 clusters on 8 CPUs: 147 s, against 24 min for legacy scE2G.
