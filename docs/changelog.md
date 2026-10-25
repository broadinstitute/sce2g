# Changelog

## Unreleased

Breaking changes; results differ from 0.1 and legacy scE2G.

- Predictors ({doc}`predictors`): features are plain modules in `sce2g.predictors`, listed in an
  explicit registry; a template, a "write a predictor" guide, `AGENTS.md` and an `add-predictor`
  skill for AI agents.
- Feature store (`sce2g.store`): each cluster's pairs, predictor inputs and columns, with
  provenance; new predictors and added score tables (by pair, element or gene) compute only their
  own columns. `sce2g run` writes it to `results/<cluster>/store/`.
- Evaluation (`sce2g.evaluate`, `sce2g evaluate`): feature sets compared on CRISPR pairs, held-out
  AUPRC and precision at 70 % recall with bootstrap intervals and paired differences.
- abc-model is merged into sce2g as {mod}`sce2g.abc` (history kept); its commands are
  `sce2g abc ...`. One reference directory (`$SCE2G_DATA`, see {doc}`install`) holds all
  reference files and models; `ABCMODEL_DATA` is gone.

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
- Kendall correlations use `threads` CPUs, by default all available ones (they ran on one).
- `predict.groups` gives each group only its own RNA cells when `rna` is a `Counts` object or a
  file (it gave every group the whole matrix); a file is read once.
- 10x `.h5` files and matrix directories keep only `Gene Expression` features (Cell Ranger ARC
  matrices also hold `Peaks`).
- ARC-E2G is the ABC score, with a warning, when fewer than two pairs have an ABC score and a
  Kendall correlation or either is constant (it raised an error or gave NaN).
- `E2G.Score.cv` of chromosomes without a held-out model (e.g. chrY) is the full model's score
  (it raised KeyError).
- `train.fit` on one chromosome, or with every fold skipped, leaves `E2G.Score` NaN, and
  `Fit.model` asks for `score_threshold` (it raised KeyError).
- `sce2g train` reads only the model features and the pair columns of the feature tables.
- The pixi environment has snapatac2, with its MACS3 requirement overridden to MACS3 3.1.
- `final_score_col` (`score_column`) now also selects the score that pairs are thresholded on,
  as in legacy scE2G; `predict.cluster` has a `score_column` argument.
- Cluster tables with a `HiC_type` other than `hic` raise an error; `ClusterSpec.hic_type` is
  removed.
- Models need RNA counts when they use any of `RNA_meanLogNorm`, `RNA_pseudobulkTPM`,
  `RNA_percentCellsDetected`, `Kendall` or `ARC.E2G.Score` (`features.uses_rna`).
- `Model.load` of an unknown model names the reference model directory and the available
  models.
- `Reference.gtf()`, `Reference.models` and the `pooch` dependency are removed.
- `sce2g.train` is loaded lazily like the other submodules.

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
